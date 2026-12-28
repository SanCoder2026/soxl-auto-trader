"""Weekly covered-call picker (advice only, no orders).

Every Monday ~9:45 ET: for the user's SOXL shares, suggest this week's Friday call strike at three
assignment-risk levels, using
  1. the live option chain (bid/ask/IV per strike, Black-Scholes chance of finishing above the strike), and
  2. SOXL's own history (research/cc1: how far a week really moves relative to 20-day volatility,
     by regime: uptrend weeks and chip-earnings/FOMC weeks move more).
The suggested strike is the HIGHER of the two answers, so neither the market nor history says the risk is above target.
Also screens other liquid weekly-option names for covered-call income.
Writes reports/covered_call_<date>.md and state/cc_pick.json.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import core

ET = ZoneInfo("America/New_York")
SHARES = 1900  # Santosh added 100 shares (Dec 2026); plan: grow to 2000
RULE_PCT = 0.30  # Santosh's rule: strike = next whole dollar above open x 1.30 (45% -> 42% Dec 7; -> 35% Dec 15 2026,
#                 research cc4; -> 30% Dec 27 2026, research cc5: only change that beat 35% after roll costs in every
#                 period (+7-25%), roll-ups in 9-15% of weeks vs 4-8%; 25% weekly and 2-week calls lost to rolls)
TARGETS = {"Safe": 0.05, "Balanced": 0.10, "Income": 0.15}
SCREEN = ["TQQQ", "QQQ", "SPY", "NVDA", "AMD", "AVGO", "MU", "TSLA", "PLTR", "META", "AMZN", "AAPL", "MSFT",
          "COIN", "MSTR", "HOOD", "IBIT", "SLV", "GLD", "SMH", "SOXX", "UPRO", "TNA", "TSLL", "NVDL", "ARM", "SMCI"]
# CPI release days (8:30am ET), from the BLS schedule (bls.gov/schedule/news_release/cpi.htm), checked Dec 12 2026.
CPI_DAYS = ["2026-12-10", "2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13", "2027-05-12", "2027-06-10",
            "2027-07-14", "2027-08-11", "2027-09-14", "2027-10-14", "2027-11-10", "2027-12-10"]
CHIPS = ["NVDA", "AVGO", "AMD", "MU", "TSM", "ASML", "QCOM", "INTC", "TXN", "AMAT", "LRCX", "KLAC", "MRVL", "ARM"]
# Fallback empirical z quantiles (weekly log move / weekly 20d-vol) if research/cc1 output is missing
Z_DEFAULT = {"all": {"0.85": 1.05, "0.9": 1.3, "0.95": 1.7}}


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def p_itm(S, K, T, iv, r=0.04):
    if T <= 0 or iv <= 0:
        return float(S > K)
    d2 = (math.log(S / K) + (r - iv * iv / 2) * T) / (iv * math.sqrt(T))
    return ncdf(d2)


def implied_vol(price, S, K, T, r=0.04):
    if price <= max(0.0, S - K) + 1e-4 or T <= 0:
        return None
    lo, hi = 0.05, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        d1 = (math.log(S / K) + (r + mid * mid / 2) * T) / (mid * math.sqrt(T))
        c = S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d1 - mid * math.sqrt(T))
        lo, hi = (lo, mid) if c > price else (mid, hi)
    return (lo + hi) / 2


def _iv_col(ch, S, T):
    out = []
    for k, m, b, yiv in zip(ch["strike"], ch["mid"], ch["bid"], ch["impliedVolatility"]):
        iv = implied_vol(m, S, k, T) if b > 0 else None
        out.append(iv if iv else max(float(yiv or 0), 0.05))
    return out


def _friday(now):
    d = now.date()
    return d + timedelta(days=(4 - d.weekday()) % 7)


def _years_left(now, expiry):
    days = np.busday_count(now.date(), expiry) + 1  # incl. today and expiry day
    frac_today = max(0.0, min(1.0, (16 - (now.hour + now.minute / 60)) / 6.5))
    return max(0.2, days - 1 + frac_today) / 252


def _chain(tk, expiry):
    exps = list(tk.options)
    if not exps:
        return None, None
    want = [e for e in exps if pd.Timestamp(e).date() <= expiry]
    e = want[-1] if want else exps[0]
    ch = tk.option_chain(e).calls.copy()
    ch["mid"] = np.where((ch["bid"] > 0) & (ch["ask"] > 0), (ch["bid"] + ch["ask"]) / 2, ch["lastPrice"])
    ch["spread"] = (ch["ask"] - ch["bid"]) / ch["mid"].replace(0, np.nan)
    return pd.Timestamp(e).date(), ch


def _events(start, end) -> list[str]:
    import yfinance as yf
    out = []
    for t in CHIPS:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=6)
            for ts in ed.index:
                d = ts.tz_convert(ET).date() if ts.tzinfo else ts.date()
                if start <= d <= end:
                    out.append(f"{t} earnings {d:%a %b %d}")
        except Exception:
            pass
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
        import events
        f = events.fomc_days(pd.bdate_range(start - timedelta(days=3), end + timedelta(days=3)))
        for d in pd.to_datetime(f.get("gap_day", pd.Series(dtype="datetime64[ns]"))):
            # events.fomc_days marks the decision day itself (2pm statement; verified vs federalreserve.gov Dec 8-9 2026)
            dec = d.date()
            if start <= dec <= end:
                out.append(f"FOMC decision {dec:%a %b %d}")
    except Exception as e:
        print("[cc] fomc lookup failed:", e)
    for d in CPI_DAYS:
        d = pd.Timestamp(d).date()
        if start <= d <= end:
            out.append(f"CPI report {d:%a %b %d} 8:30am")
    return out


def _z_table():
    p = core.STATE.parent / "research" / "cc1_summary.json"
    try:
        return json.loads(p.read_text())["z_by_regime"]
    except Exception:
        return Z_DEFAULT


def pick_soxl(now, shares=SHARES):
    import yfinance as yf
    tk = yf.Ticker("SOXL")
    h = tk.history(period="1y", interval="1d", auto_adjust=True)
    S = float(tk.fast_info["last_price"])
    lr = np.log(h["Close"]).diff()
    rv20 = float(lr.tail(20).std() * math.sqrt(252))
    try:  # cross-check with the index (no splits): SOXL ~ 3x ^SOX
        sx = np.log(yf.Ticker("^SOX").history(period="3mo")["Close"]).diff().tail(20)
        rv_idx = float(sx.std() * math.sqrt(252) * 3)
        if not (0.3 * rv_idx < rv20 < 2.5 * rv_idx):
            print(f"[cc] SOXL rv20 {rv20:.2f} looks wrong vs 3x SOX {rv_idx:.2f}; using the index")
            rv20 = rv_idx
    except Exception:
        pass
    sma50 = float(h["Close"].tail(50).mean())
    lastwk = float(h["Close"].iloc[-1] / h["Close"].iloc[-6] - 1)
    expiry = _friday(now)
    exp_used, ch = _chain(tk, expiry)
    T = _years_left(now, exp_used)
    monday = now.date() - timedelta(days=now.weekday())
    ev = _events(monday, exp_used)
    uptrend = S > sma50 and lastwk > 0
    event = any(("earnings" in e and e.split()[0] in ("NVDA", "AVGO", "AMD", "MU")) or "FOMC" in e for e in ev)
    regime = "event" if event else ("uptrend" if uptrend else "all")
    zt = _z_table()
    zrow = zt.get(regime) or zt.get("all")
    sig_w = rv20 * math.sqrt(T)

    ch = ch[(ch["strike"] > S) & (ch["mid"] > 0)].copy()
    ch["iv"] = _iv_col(ch, S, T)
    ch["p_itm"] = [p_itm(S, k, T, iv) for k, iv in zip(ch["strike"], ch["iv"])]
    ch["otm_pct"] = ch["strike"] / S - 1
    contracts = shares // 100
    picks = {}
    for name, tgt in TARGETS.items():
        zq = float(np.interp(1 - tgt, [0.85, 0.90, 0.95],
                             [zrow.get("0.85", 1.05), zrow.get("0.9", 1.3), zrow.get("0.95", 1.7)]))
        k_hist = S * math.exp(zq * sig_w)
        ok = ch[(ch["p_itm"] <= tgt) & (ch["strike"] >= k_hist)]
        if not len(ok):
            continue
        row = ok.sort_values("strike").iloc[0]
        income = float(row["mid"] * 100 * contracts)
        picks[name] = dict(target=tgt, strike=float(row["strike"]), otm_pct=float(row["otm_pct"]),
                           bid=float(row["bid"]), ask=float(row["ask"]), mid=float(row["mid"]),
                           market_p_assign=float(row["p_itm"]), hist_strike=float(k_hist),
                           iv=float(row["iv"]), oi=int(row.get("openInterest") or 0),
                           contracts=int(contracts), income=income, yield_wk=float(row["mid"] / S))
    # Santosh's own rule: sell just beyond the 2-sigma weekly range. Two sigmas: the option market's (ATM implied vol)
    # and SOXL's actual recent swings (20-day realized). Strike = first listed strike at/above S*exp(2*sigma_week).
    atm = ch[ch["bid"] > 0]
    atm = atm.iloc[(atm["strike"] - S).abs().argsort()[:2]] if len(atm) else atm
    iv_atm = float(atm["iv"].mean()) if len(atm) else float("nan")
    zt_all = (_z_table().get("all") or Z_DEFAULT["all"])
    for name, sig in (("2σ (option IV)", iv_atm), ("2σ (actual swings)", rv20)):
        if not (sig == sig) or sig < 0.25 * rv20:  # no live quotes (pre-market) -> IV unreliable, skip
            continue
        k2 = S * math.exp(2 * sig * math.sqrt(T))
        ok = ch[ch["strike"] >= k2].sort_values("strike")
        if not len(ok):
            continue
        row = ok.iloc[0]
        z_hist = math.log(row["strike"] / S) / sig_w
        p_hist = float(1 - ncdf(z_hist * 1.2816 / zt_all.get("0.9", 1.3)))
        picks[name] = dict(target=p_hist, strike=float(row["strike"]), otm_pct=float(row["otm_pct"]),
                           bid=float(row["bid"]), ask=float(row["ask"]), mid=float(row["mid"]),
                           market_p_assign=float(row["p_itm"]), hist_strike=float(k2), iv=float(row["iv"]),
                           oi=int(row.get("openInterest") or 0), contracts=int(contracts),
                           income=float(row["mid"] * 100 * contracts), yield_wk=float(row["mid"] / S), sigma=sig)
    return dict(listed_strikes=[float(x) for x in ch["strike"]], time=now.isoformat(), price=S, rv20=rv20, iv_atm=iv_atm, expiry=str(exp_used), years=T, regime=regime,
                uptrend=bool(uptrend), lastwk=lastwk, above_sma50=bool(S > sma50), events=ev, picks=picks)


def screen(now, target_p=0.15):
    import yfinance as yf
    rows = []
    expiry = _friday(now)
    for t in SCREEN:
        try:
            tk = yf.Ticker(t)
            S = float(tk.fast_info["last_price"])
            exp_used, ch = _chain(tk, expiry)
            if exp_used is None or (exp_used - expiry).days > 0 or (expiry - exp_used).days > 2:
                continue  # no weekly expiring this week
            T = _years_left(now, exp_used)
            # Only strikes with a real bid, and only IVs solved from those mids: yfinance's own impliedVolatility
            # is often near zero at the open, which made 1%-OTM strikes show a 1-3% assignment chance (Dec 14 fix).
            ch = ch[(ch["strike"] > S) & (ch["bid"] > 0) & (ch["mid"] > 0)].copy()
            ch["iv"] = [implied_vol(m, S, k, T) for k, m in zip(ch["strike"], ch["mid"])]
            ch = ch[ch["iv"].notna() & (ch["iv"] > 0.05)]
            ch["p"] = [p_itm(S, k, T, iv) for k, iv in zip(ch["strike"], ch["iv"])]
            ok = ch[ch["p"] <= target_p].sort_values("strike")
            if not len(ok):
                continue
            r = ok.iloc[0]
            h = tk.history(period="1y")["Close"]
            rows.append(dict(ticker=t, price=S, strike=float(r["strike"]), otm_pct=float(r["strike"] / S - 1),
                             mid=float(r["mid"]), yield_wk=float(r["mid"] / S), p_assign=float(r["p"]),
                             iv=float(r["iv"]), spread=float(r["spread"]) if pd.notna(r["spread"]) else 9,
                             oi=int(r.get("openInterest") or 0), ret_1y=float(h.iloc[-1] / h.iloc[0] - 1),
                             above_200d=bool(h.iloc[-1] > h.tail(200).mean()),
                             cost_100=float(S * 100)))
        except Exception as e:
            print("[cc] screen", t, str(e)[:80])
    d = pd.DataFrame(rows)
    if not len(d):
        return d
    d = d[(d["spread"] <= 0.15) & (d["oi"] >= 100)]
    # rank: weekly yield at ~15% assignment chance, penalize names in a downtrend (premium doesn't cover falling shares)
    d["score"] = d["yield_wk"] * np.where(d["above_200d"], 1.0, 0.6)
    return d.sort_values("score", ascending=False)


BIG_MOVE = 0.10   # Santosh, Dec 27 2026 (research cc6): if LAST week (Mon open -> Fri close) moved more than 10%,
RULE_UP, RULE_DOWN = 0.25, 0.35  # use 25% after a big up week and 35% after a big down week; otherwise RULE_PCT (30%).
#  cc6 full routine vs fixed 30%: roll-up weeks 7.3/14.5/12.2% vs 9.0/16.7/14.3% (2010+/2020+/2024+),
#  premium/week +2% / +5% / -3%.


def week_rule_pct(now=None):
    """(pct, last_week_return) for the current week, from last week's Monday open -> Friday close."""
    try:
        import yfinance as yf
        now = now or datetime.now(ET)
        h = yf.Ticker("SOXL").history(period="1mo", interval="1d", auto_adjust=False)
        h.index = h.index.tz_localize(None) if h.index.tz is not None else h.index
        monday = pd.Timestamp((now.date() - timedelta(days=now.weekday())))
        prev = h[(h.index >= monday - pd.Timedelta(days=7)) & (h.index < monday)]
        if prev.empty:
            return RULE_PCT, None
        r = float(prev["Close"].iloc[-1] / prev["Open"].iloc[0] - 1)
        return (RULE_UP if r > BIG_MOVE else RULE_DOWN if r < -BIG_MOVE else RULE_PCT), r
    except Exception as e:
        print(f"[cc] week_rule_pct fell back to {RULE_PCT:.0%}: {e}")
        return RULE_PCT, None


def _rule_note(pct, r):
    if r is None:
        return f"{pct:.0%} rule"
    why = "big up week" if r > BIG_MOVE else "big down week" if r < -BIG_MOVE else "normal week"
    return f"{pct:.0%} rule (last week {r:+.1%}: {why})"


PUT_PCT = 0.35  # Santosh's cash-secured put rule (Dec 19 2026, research put1-3): strike = whole dollar below open x 0.65
PUT_CONTRACTS = 1  # starting with 1 put to study it


def put_pick(now, contracts=PUT_CONTRACTS):
    """Weekly cash-secured put on SOXL: whole-dollar strike just below Monday's open x (1-PUT_PCT), this week's
    expiry. No defensive rolling (put2: it lost money at every distance); roll UP same week Mon-Wed for a credit if
    SOXL rises; if assigned, sell covered calls AT the put strike (put3: all 30-40% assignments since 2010 were back
    at the strike within ~1 week). Returns a dict and markdown lines."""
    import yfinance as yf
    tk = yf.Ticker("SOXL")
    try:
        op = float(tk.history(period="1d", interval="1m")["Open"].iloc[0])
    except Exception:
        op = float(tk.fast_info["open"])
    S = float(tk.fast_info["last_price"])
    fri = _friday(now)
    exps = [e for e in tk.options if pd.Timestamp(e).date() <= fri]
    e = exps[-1] if exps else tk.options[0]
    ch = tk.option_chain(e).puts.copy()
    ch["mid"] = np.where((ch["bid"] > 0) & (ch["ask"] > 0), (ch["bid"] + ch["ask"]) / 2, ch["lastPrice"])
    line = math.floor(op * (1 - PUT_PCT))
    below = ch[ch["strike"] <= line + 1e-9].sort_values("strike")
    if not len(below):
        return {}, ["## Weekly cash-secured put", "", "No listed put strike at or below the 35% line."]
    r = below.iloc[-1]
    K = float(r.strike); T = _years_left(now, pd.Timestamp(e).date())
    iv = implied_vol(float(r["mid"]) + S - K * math.exp(-0.04 * T), S, K, T) if r["mid"] > 0 else None  # via parity
    p_asg = (1 - p_itm(S, K, T, iv)) if iv else None  # P(S_T < K) = 1 - P(call ITM)
    ev = _events(now.date(), fri)
    big = [x for x in ev if x.split()[0] in ("NVDA", "AVGO", "AMD", "MU") or "FOMC" in x]
    out = {"expiry": e, "open": round(op, 2), "price": round(S, 2), "line": line, "strike": K, "bid": float(r.bid),
           "ask": float(r.ask), "mid": round(float(r["mid"]), 2), "contracts": contracts,
           "cash_needed": round(K * 100 * contracts, 0), "income": round(float(r["mid"]) * 100 * contracts, 0),
           "yield_on_cash": round(float(r["mid"]) / K * 100, 2), "p_assign": None if p_asg is None else round(p_asg, 3),
           "skip_week": bool(big), "events": big}
    L = ["## Weekly cash-secured put (35% rule, starting with 1 contract)", "",
         f"Open ${op:.2f} · line open x 0.65 = ${op * (1 - PUT_PCT):.2f} → **sell the ${K:g} put, expiry {e}**", "",
         f"Bid {r.bid:.2f} / ask {r.ask:.2f} / mid {out['mid']:.2f} → about **${out['income']:,.0f}** for {contracts} contract(s); "
         f"cash to set aside **${out['cash_needed']:,.0f}** (yield {out['yield_on_cash']:.2f}% for the week)"
         + (f"; market-implied chance of assignment {p_asg:.0%}" if p_asg is not None else ""), "",
         ("**Skip this week** — " + "; ".join(big) if big else "No chip-earnings/FOMC brake this week."), "",
         "Rules: no defensive roll-down; Mon–Wed, if SOXL rises, roll UP same expiry to the new 35% line for a credit; "
         "if assigned, sell covered calls AT the put strike until called away (history: back at the strike within ~1 week)."]
    return out, L


def two_week_option(base, wk_pct, rule_k, now, contracts=SHARES // 100):
    """Holiday / thin weeks (Santosh, Dec 28 2026): when this week has a market holiday or the rule strike bids under
    $0.10, also show the NEXT week's expiry. Two lines: the same % (more premium, but research cc5: a 2-week call at the
    weekly distance needs a roll ~2x as often) and the weekly % + 10 points (cc5: about the same roll risk as weekly)."""
    import yfinance as yf
    tk = yf.Ticker("SOXL")
    fri = _friday(now)
    e1, c1 = _chain(tk, fri)
    e2, c2 = _chain(tk, fri + timedelta(days=7))
    if c1 is None or c2 is None:
        return []
    c1, c2 = c1.set_index("strike"), c2.set_index("strike")
    holiday = e1.weekday() != 4 or now.weekday() != 0
    up1 = [k for k in c1.index if k >= rule_k]
    bid1 = float(c1.loc[up1[0], "bid"]) if up1 else 0.0
    if not (holiday or bid1 < 0.10):
        return []
    why = "holiday week" if holiday else f"rule strike bids only ${bid1:.2f}"
    L = ["", f"## 2-week option ({why}) — expiry {e2}", "",
         f"This week's rule strike ${rule_k:.0f} bids ${bid1:.2f} (${bid1 * 100 * contracts:,.0f} for {contracts} contracts).", "",
         "| Choice | Strike | Above open | Bid | Mid | Income for %d | Roll-up trigger (open ≥) |" % contracts, "|---|---|---|---|---|---|---|"]
    for label, pct in ((f"same {wk_pct:.0%} line", wk_pct), (f"{wk_pct + 0.10:.0%} line (same roll risk as weekly)", wk_pct + 0.10)):
        k = float(math.ceil(base * (1 + pct)))
        ks = [x for x in c2.index if x >= k]
        if not ks:
            continue
        k = ks[0]; b = float(c2.loc[k, "bid"]); m = float(c2.loc[k, "mid"])
        L.append(f"| {label} | ${k:g} | {k / base - 1:+.0%} | {b:.2f} | {m:.2f} | ${m * 100 * contracts:,.0f} | ${k * 0.9:.2f} |")
    L += ["", "Research cc5: in normal weeks 2-week calls did not beat weekly ones after roll costs; use this only when the week is short or thin."]
    return L


def run(shares=SHARES):
    now = datetime.now(ET)
    res = pick_soxl(now, shares)
    scr = screen(now)
    res["screen"] = scr.head(10).to_dict("records") if len(scr) else []
    if not (9 * 60 + 30 <= now.hour * 60 + now.minute <= 16 * 60) or now.weekday() > 4:
        res["note"] = "Run outside market hours: bids/asks are stale, treat as a dry run."
    try:
        png = core.REPORTS / f"cc_sigma_{now:%Y-%m-%d}.png"
        res["vol_matched"] = sigma_chart(res, png)
    except Exception as e:
        print("[cc] sigma chart failed:", e)
    core.write_json(core.STATE / "cc_pick.json", res)
    L = [f"# Covered-call pick — week of {now:%b %d, %Y}", "",
         f"SOXL ${res['price']:.2f} at {now:%H:%M} ET · expiry {res['expiry']} · 20-day vol {res['rv20']:.0%} · option IV {res.get('iv_atm') or float('nan'):.0%} · "
         f"regime: {res['regime']}", ""]
    if res.get("note"):
        L += ["**" + res["note"] + "**", ""]
    L.append("Events this week: " + ("; ".join(res["events"]) if res["events"] else "none found"))
    L += ["", "| Pick | Strike | Above price | Chance assigned (market) | Premium (mid) | Income for "
          f"{shares // 100} contracts | Weekly yield |", "|---|---|---|---|---|---|---|"]
    for n, p in res["picks"].items():
        L.append(f"| {n} (~{p['target']:.0%} by history) | ${p['strike']:.2f} | +{p['otm_pct']:.1%} | {p['market_p_assign']:.0%} | "
                 f"${p['mid']:.2f} (bid {p['bid']:.2f}) | ${p['income']:,.0f} | {p['yield_wk']:.2%} |")
    vm = res.get("vol_matched")
    if vm:
        L += ["", f"## Check against history: {vm['n']} SOXL weeks with similar volatility "
              f"({vm['rv_lo']:.0%}–{vm['rv_hi']:.0%})", "",
              f"Monday open → Friday close in those weeks: average {vm['mean']:+.1f}%, sigma {vm['sd']:.1f}%; "
              f"{vm['share_above_2sd']:.0%} of weeks closed above +2σ.", "",
              "| Level | History-percentile strike | Live pick strike | How often a live-pick strike was beaten in those weeks |",
              "|---|---|---|---|"]
        for n in ("Income", "Balanced", "Safe"):
            lp = res["picks"].get(n)
            L.append(f"| {n} | ${vm['strikes'][n]:.2f} ({vm['pct'][n]:+.0f}%) | "
                     + (f"${lp['strike']:.2f} ({lp['otm_pct']:+.0%}) | {vm['assigned_at_live'][n]:.0%} |" if lp else "n/a | |"))
        for n in ("2σ (option IV)", "2σ (actual swings)"):
            lp = res["picks"].get(n)
            if lp:
                L.append(f"| {n} | | ${lp['strike']:.2f} ({lp['otm_pct']:+.0%}) | {vm['assigned_at_live'][n]:.0%} |")
        # Santosh's rule: the HIGHEST of (model, history, Monday-morning open +RULE_PCT), rounded up to a listed strike
        # Santosh's rule uses MONDAY'S OPEN, not the price when the report runs (Dec 14: open $33.82 -> $49, not $51)
        try:
            import yfinance as yf
            base = float(yf.Ticker("SOXL").fast_info["open"]) or res["price"]
        except Exception:
            base = res["price"]
        wk_pct, wk_ret = week_rule_pct()
        floor45 = float(math.ceil(base * (1 + wk_pct)))  # next whole dollar above open x (1+this week's %)
        strikes = sorted(res.get("listed_strikes", []))
        L += ["", f"**Final picks — highest of model, history and Santosh's {_rule_note(wk_pct, wk_ret)} line (${floor45:.0f}):**", ""]
        fin = {}
        for n in ("Income", "Balanced", "Safe"):
            lp = res["picks"].get(n)
            cands = {"model": lp["strike"] if lp else 0, "history": vm["strikes"][n], f"+{wk_pct:.0%} rule": floor45}
            src = max(cands, key=cands.get)
            k = cands[src]
            up = [x for x in strikes if x >= k - 1e-9]
            k = up[0] if up else k
            fin[n] = {"strike": k, "from": src}
            L.append(f"- {n}: ${k:.2f} ({k / res['price'] - 1:+.0%}) — set by {src}")
        res["final"] = fin
        try:
            L += two_week_option(base, wk_pct, floor45, now)
        except Exception as e:
            print("[cc] 2-week option failed:", e)
        core.write_json(core.STATE / "cc_pick.json", res)
        L += ["", f"Chart: reports/cc_sigma_{now:%Y-%m-%d}.png"]
    L += ["", "Place a limit order at or near the mid, not at market. If SOXL closes within ~3% of your strike on "
          "Wed/Thu, consider rolling up-and-out for a credit.", "", "## Other weekly covered-call candidates (~15% assignment chance)", "",
          "| Ticker | Price | Strike | Above | Weekly yield | Chance assigned | 1-yr return | Above 200-day | 100 shares cost |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["screen"]:
        L.append(f"| {r['ticker']} | ${r['price']:.2f} | ${r['strike']:.2f} | +{r['otm_pct']:.1%} | {r['yield_wk']:.2%} | "
                 f"{r['p_assign']:.0%} | {r['ret_1y']:+.0%} | {'yes' if r['above_200d'] else 'no'} | ${r['cost_100']:,.0f} |")
    try:
        pp, PL = put_pick(now)
        res["put"] = pp; core.write_json(core.STATE / "cc_pick.json", res)
        L += [""] + PL
    except Exception as e:
        print("[cc] put pick failed:", e)
    (core.REPORTS / f"covered_call_{now:%Y-%m-%d}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return res


def roll_check(spec: str, shift: float = -5.0, cap_p: float = 0.10, out: bool = False):
    """Evaluate rolling existing short calls (same expiry) by `shift` dollars.
    spec like "60:5,62:5,64:5,65:3" (strike:contracts). Uses live chain + this week's vol history."""
    import yfinance as yf
    now = datetime.now(ET)
    tk = yf.Ticker("SOXL")
    S = float(tk.fast_info["last_price"])
    h = tk.history(period="3mo", auto_adjust=True)
    rv20 = float(np.log(h["Close"]).diff().tail(20).std() * math.sqrt(252))
    exp_used, ch = _chain(tk, _friday(now))
    T = _years_left(now, exp_used)
    ch = ch.set_index("strike")
    ivs = dict(zip(ch.index, _iv_col(ch.reset_index(), S, T)))
    ch_new, ivs_new, T_new, exp_new = ch, ivs, T, exp_used
    if out:  # sell the new strike in NEXT week's expiry (diagonal roll up-and-out / out)
        exp_new, ch2 = _chain(tk, _friday(now) + timedelta(days=7))
        T_new = _years_left(now, exp_new)
        ch_new = ch2.set_index("strike")
        ivs_new = dict(zip(ch_new.index, _iv_col(ch_new.reset_index(), S, T_new)))
    zt = _z_table().get("all", Z_DEFAULT["all"])
    sig_w = rv20 * math.sqrt(T)

    def hist_p(K, T_=None):  # chance of closing above K from SOXL's own history (z-quantile interpolation)
        z = math.log(K / S) / (rv20 * math.sqrt(T_ or T))
        # normal tail rescaled so SOXL's historical 90th-percentile week maps to exactly 10% (no 5-15% cap)
        return float(1 - ncdf(z * 1.2816 / zt["0.9"]))

    rows, tot_credit = [], 0.0
    for part in spec.split(","):
        k, n = part.split(":"); k = float(k); n = int(n); k2 = k + shift
        if k not in ch.index or k2 not in ch_new.index:
            rows.append(f"| {k:g} → {k2:g} | {n} | strike not listed | | | |"); continue
        buy, sell = float(ch.loc[k, "ask"] or ch.loc[k, "mid"]), float(ch_new.loc[k2, "bid"] or 0)
        credit = (sell - buy) * 100 * n
        tot_credit += credit
        p_old, p_new = p_itm(S, k, T, ivs[k]), p_itm(S, k2, T_new, ivs_new[k2])
        rows.append(f"| {k:g} → {k2:g} | {n} | buy back {buy:.2f}, sell {sell:.2f} | ${credit:+,.0f} | "
                    f"{p_old:.0%} → {p_new:.0%} | {hist_p(k):.0%} → {hist_p(k2, T_new):.0%} |")
    L = [f"# Roll check {now:%a %b %d %H:%M} ET", "",
         f"SOXL ${S:.2f} · buy back {exp_used} · sell {exp_new}{' (NEXT WEEK)' if out else ''} · 20-day vol {rv20:.0%} · "
         f"σ left {sig_w:.0%}", "",
         "| Roll | Contracts | Prices (ask/bid) | Net credit | Chance assigned (market) | Chance assigned (SOXL history) |",
         "|---|---|---|---|---|---|", *rows, "", f"Total net credit if all rolled: ${tot_credit:+,.0f}"]
    (core.REPORTS / f"roll_check_{now:%Y-%m-%d}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def vol_matched_weeks(rv_now: float, n_weeks: int = 120):
    """SOXL weeks since 2010 whose starting 20-day volatility was closest to today's.
    Move = first trading day's OPEN -> last trading day's CLOSE (the user's Monday-sell, Friday-expiry window)."""
    import yfinance as yf
    h = yf.Ticker("SOXL").history(start="2010-03-01", auto_adjust=True)
    h.index = h.index.tz_localize(None)
    lr = np.log(h["Close"]).diff()
    rv = lr.rolling(20).std() * math.sqrt(252)
    wk = h.index.to_period("W-FRI")
    rows = []
    for p, g in h.groupby(wk):
        if len(g) < 3:
            continue
        prev = rv[rv.index < g.index[0]]
        if not len(prev) or pd.isna(prev.iloc[-1]):
            continue
        rows.append(dict(week=g.index[0].date(), rv=float(prev.iloc[-1]),
                         move=float(g["Close"].iloc[-1] / g["Open"].iloc[0] - 1),
                         high=float(g["High"].max() / g["Open"].iloc[0] - 1)))
    W = pd.DataFrame(rows)
    W["dist"] = (np.log(W["rv"]) - math.log(rv_now)).abs()
    M = W.nsmallest(n_weeks, "dist").sort_values("week")
    return W, M


def sigma_chart(res, png_path):
    """Histogram of Monday-open -> Friday-close moves in similar-volatility weeks, with sigma bands and both sets of picks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, rv_now = res["price"], res["rv20"]
    W, M = vol_matched_weeks(rv_now)
    mv = M["move"] * 100
    mu, sd = float(mv.mean()), float(mv.std())
    emp = {"Income": float(np.percentile(mv, 85)), "Balanced": float(np.percentile(mv, 90)),
           "Safe": float(np.percentile(mv, 95))}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    ax.hist(mv, bins=30, color="#9db4d6", edgecolor="white")
    for k, ls in ((1, ":"), (2, "--")):
        for sgn in (-1, 1):
            ax.axvline(mu + sgn * k * sd, color="#555", ls=ls, lw=1)
        ax.text(mu + k * sd, ax.get_ylim()[1] * 0.97, f"+{k}σ\n{mu + k * sd:+.0f}%", ha="center", va="top", fontsize=7, color="#333")
    colors = {"Income": "#2a9d8f", "Balanced": "#e9a03b", "Safe": "#d1495b"}
    for n, q in emp.items():
        ax.axvline(q, color=colors[n], lw=2, alpha=0.6)
    for n, p in res["picks"].items():
        if n in colors:
            ax.axvline(p["otm_pct"] * 100, color=colors[n], lw=2, ls="-.")
    ax.set_title(f"SOXL Mon open → Fri close, {len(M)} weeks with 20-day vol near today's {rv_now:.0%} "
                 f"(range {M['rv'].min():.0%}–{M['rv'].max():.0%})", fontsize=8)
    ax.set_xlabel("weekly move %  ·  solid = history-percentile strike, dash-dot = live pick", fontsize=8)
    ax.set_ylabel("weeks", fontsize=8)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c, lw=2, label=n) for n, c in colors.items()], fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(png_path); plt.close(fig)
    return dict(n=len(M), rv_lo=float(M["rv"].min()), rv_hi=float(M["rv"].max()), mean=mu, sd=sd,
                pct={n: q for n, q in emp.items()},
                strikes={n: S * (1 + q / 100) for n, q in emp.items()},
                assigned_at_live={n: float((mv > p["otm_pct"] * 100).mean()) for n, p in res["picks"].items()},
                share_above_2sd=float((mv > mu + 2 * sd).mean()))


def manage(spec: str, rule_pct: float | None = None, near: float = 0.10):
    """Santosh's weekly covered-call management rules (RULE_PCT, now 30%), applied to today's OPEN:
      * SOXL fell: roll DOWN (same expiry) to today's open x (1+RULE_PCT) (rounded up to a whole dollar) if that strike is lower and the roll pays a credit.
      * SOXL open within 10% of a strike: roll diagonally UP-AND-OUT to next week's expiry at today's open x (1+RULE_PCT)
        (highest listed strike that still nets a credit or about even).
      * otherwise: hold.
    spec "60:5,62:5" (strike:contracts). Writes reports/cc_manage_<date>.md."""
    import yfinance as yf
    now = datetime.now(ET)
    tk = yf.Ticker("SOXL")
    try:
        bars = tk.history(period="1d", interval="1m")
        op = float(bars["Open"].iloc[0])
    except Exception:
        op = float(tk.fast_info["open"])
    S = float(tk.fast_info["last_price"])
    fri = _friday(now)
    exp1, ch1 = _chain(tk, fri)
    exp2, ch2 = _chain(tk, fri + timedelta(days=7))
    c1, c2 = ch1.set_index("strike"), ch2.set_index("strike")
    C1, C2 = c1, c2
    wk_ret = None
    if rule_pct is None:
        rule_pct, wk_ret = week_rule_pct(now)
    target = float(math.ceil(op * (1 + rule_pct)))  # next whole dollar above the line
    # Brakes on rolling DOWN (research cc3, Dec 7 2026). The only assignment in 16 years of the 42% routine came
    # after a midweek roll-down into NVIDIA's May 2023 earnings week; blocking roll-downs in chip-earnings/FOMC
    # weeks removed it at ~6% less premium. Santosh also chose no roll-downs on Thursday/Friday.
    monday = now.date() - timedelta(days=now.weekday())
    ev = _events(monday, fri)
    big_ev = [e for e in ev if "FOMC" in e or e.split()[0] in ("NVDA", "AVGO", "AMD", "MU")]
    late = now.weekday() >= 3
    h = tk.history(period="6mo", auto_adjust=True)["Close"]
    rv = float(np.log(h).diff().tail(20).std() * math.sqrt(252))
    dd60 = float(h.iloc[-1] / h.tail(60).max() - 1)
    rebound = rv >= 1.2 or dd60 <= -0.40
    # CPI: the report lands at 8:30am, before the open. Don't roll DOWN the day before it (a hot/cool print can gap
    # SOXL 5-10% at the open); on CPI day itself the open already reflects the number, so the normal rule applies.
    cpi_eve = any(pd.Timestamp(d).date() == (now + timedelta(days=3 if now.weekday() == 4 else 1)).date() for d in CPI_DAYS)
    if cpi_eve:
        big_ev = big_ev + ["CPI report tomorrow 8:30am"]
    brake = late or bool(big_ev)
    L = [f"# Covered-call management {now:%a %b %d %H:%M} ET", "",
         f"SOXL open ${op:.2f} · now ${S:.2f} · your {_rule_note(rule_pct, wk_ret)} line from today's open: **${target:.2f}** · "
         f"this expiry {exp1}, next {exp2}", "",
         ("**Roll-downs paused today:** " + ("Thursday/Friday rule; " if late else "") +
          (f"big event this week ({'; '.join(big_ev)})" if big_ev else "") if brake else "Roll-downs allowed today."),
         (f"**Rebound-risk warning:** 20-day vol {rv:.0%}, SOXL {dd60:+.0%} from its 60-day high. Weeks like this "
          "produced most of SOXL's +30% weeks (16% of such weeks vs 1.4% otherwise); watch the 10% roll-up trigger closely."
          if rebound else f"Rebound risk normal (20-day vol {rv:.0%}, {dd60:+.0%} from 60-day high)."), "",
         "| Leg | Contracts | Open vs strike | Rule says | Suggested trade | Net credit |", "|---|---|---|---|---|---|"]
    total = 0.0
    chains = {}

    def _pair(leg_exp):
        """(this-leg chain, its expiry, next chain, next expiry) for a leg expiring on leg_exp (a later week allowed)."""
        if leg_exp is None or leg_exp == exp1:
            return C1, exp1, C2, exp2
        if leg_exp not in chains:
            ea, ca = _chain(tk, leg_exp)
            eb, cb = _chain(tk, leg_exp + timedelta(days=7))
            chains[leg_exp] = (ca.set_index("strike"), ea, cb.set_index("strike"), eb)
        return chains[leg_exp]

    for part in spec.split(","):
        leg_exp = None
        if "@" in part:  # "49:19@2027-01-08" = a leg that expires in a later week (Dec 28 2026: 2-week sale)
            part, d = part.split("@"); leg_exp = pd.Timestamp(d).date()
        k, n = part.split(":"); k = float(k); n = int(n)
        c1, e1, c2, e2 = _pair(leg_exp)
        gap = k / op - 1
        buy = float(c1.loc[k, "ask"]) if k in c1.index and c1.loc[k, "ask"] > 0 else float(c1.loc[k, "mid"]) if k in c1.index else float("nan")
        if gap <= near:  # within 10%: roll up and out
            # Price next-week strikes at the bid; at the open yfinance often has no bids yet, so fall back to the mid
            # (flagged). Pick the highest strike >= the rule line that pays a credit; if none does, the credit strike
            # closest below the line (Dec 18 fix: the line was $58 but no Dec 24 strike up there had a quote).
            c2p = c2.assign(px=np.where(c2["bid"] > 0, c2["bid"], c2["mid"]), src=np.where(c2["bid"] > 0, "bid", "mid"))
            cand = c2p[(c2p.index > k) & (c2p["px"] > 0)].sort_index()
            ok = cand[cand["px"] >= buy - 0.02]
            above = ok[ok.index >= target]
            pick = above.index.max() if len(above) else (ok.index.max() if len(ok) else None)
            if pick is None:
                L.append(f"| ${k:g} | {n} | {gap:+.0%} | roll up & out | no Dec-next strike above ${k:g} pays a credit "
                         f"(buy-back {buy:.2f}) — roll to the next expiry after it or accept a small debit | |"); continue
            px, src = float(cand.loc[pick, "px"]), cand.loc[pick, "src"]
            cr = (px - buy) * 100 * n; total += cr
            L.append(f"| ${k:g} | {n} | {gap:+.0%} | within {near:.0%} → roll UP & OUT | buy back ${k:g} ({e1}) at {buy:.2f}, "
                     f"sell ${pick:g} ({e2}) at {px:.2f} ({src}){'' if pick >= target else f'; rule line ${target:.0f} has no credit'} | ${cr:+,.0f} |")
        elif target < k and brake:
            L.append(f"| ${k:g} | {n} | {gap:+.0%} | stay put (roll-down paused) | — | |")
        elif target < k:  # fell: roll down to the new +RULE_PCT line, same expiry, only for a credit
            dn = c1[(c1.index >= target) & (c1.index < k) & (c1["bid"] > 0)].sort_index()
            if not len(dn):
                L.append(f"| ${k:g} | {n} | {gap:+.0%} | hold | no lower strike quoted above ${target:.2f} | |"); continue
            pick = dn.index.min()
            cr = (float(c1.loc[pick, "bid"]) - buy) * 100 * n
            if cr <= 0:
                L.append(f"| ${k:g} | {n} | {gap:+.0%} | hold (roll-down pays nothing) | ${k:g}→${pick:g} would net ${cr:+,.0f} | |"); continue
            total += cr
            L.append(f"| ${k:g} | {n} | {gap:+.0%} | SOXL fell → roll DOWN | buy back ${k:g} at {buy:.2f}, sell ${pick:g} at "
                     f"{c1.loc[pick, 'bid']:.2f} (same expiry) | ${cr:+,.0f} |")
        else:
            L.append(f"| ${k:g} | {n} | {gap:+.0%} | hold | — | |")
    L += ["", f"Total net credit if all suggested trades are done: ${total:+,.0f}. Prices use bid/ask (conservative); "
          "a limit at the mid usually fills better."]
    (core.REPORTS / f"cc_manage_{now:%Y-%m-%d}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def board(strike_lo: float = 1.0, strike_hi: float = 1.8):
    """Daily covered-call board (Dec 17 2026): needs no strikes from anyone. Prices every listed strike between
    open x strike_lo and open x strike_hi for THIS week's and NEXT week's expiry, so roll credits for any position
    can be read off (credit = next-week bid of the new strike - this-week ask of the old strike).
    If state/cc_positions.txt holds a spec like '44:15,45:4', also runs manage() on it.
    Writes reports/cc_board_<date>.md and state/cc_board.json."""
    import json
    import yfinance as yf
    from .core import REPORTS, STATE
    now = datetime.now(ET)
    tk = yf.Ticker("SOXL")
    try:
        op = float(tk.history(period="1d", interval="1m")["Open"].iloc[0])
    except Exception:
        op = float(tk.fast_info["open"])
    S = float(tk.fast_info["last_price"])
    fri = _friday(now)
    rp, wr = week_rule_pct(now)
    out = {"time": f"{now:%Y-%m-%d %H:%M}", "open": round(op, 2), "price": round(S, 2),
           "rule_line": float(math.ceil(op * (1 + rp))), "rule_pct": rp, "last_week_return": wr, "expiries": {}}
    md = [f"# SOXL covered-call board {now:%a %b %d %H:%M} ET", "",
          f"Open ${op:.2f} · now ${S:.2f} · {_rule_note(rp, wr)} line (open x {1 + rp:.2f}): **${out['rule_line']:.0f}** · "
          f"roll-up trigger = strike x 0.90", ""]
    for label, target in (("this week", fri), ("next week", fri + timedelta(days=7))):
        exp, ch = _chain(tk, target)
        if ch is None:
            continue
        ch = ch[(ch["strike"] >= op * strike_lo) & (ch["strike"] <= op * strike_hi)]
        rows = [{"strike": float(r.strike), "bid": float(r.bid), "ask": float(r.ask), "mid": round(float(r.mid), 2)}
                for r in ch.itertuples()]
        out["expiries"][label] = {"expiry": str(exp), "rows": rows}
        md += [f"## {label}: expiry {exp}", "", "| Strike | % above open | Bid | Ask | Mid | Trigger (open ≥) |",
               "|---|---|---|---|---|---|"]
        md += [f"| ${x['strike']:.0f} | {x['strike'] / op - 1:+.0%} | {x['bid']:.2f} | {x['ask']:.2f} | {x['mid']:.2f} | "
               f"${x['strike'] * 0.9:.2f} |" for x in rows]
        md.append("")
    (REPORTS / f"cc_board_{now:%Y-%m-%d}.md").write_text("\n".join(md))
    (STATE / "cc_board.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))
    pos = STATE / "cc_positions.txt"
    if pos.exists() and pos.read_text().strip():
        try:
            manage(pos.read_text().strip())
        except Exception as e:
            print("[board] manage failed:", e)
    return out
