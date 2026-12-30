"""CC7 (Dec 29 2026): strategy lab for Santosh's SOXL money now that Robinhood approved Level 3 options
(spreads allowed; no naked calls, no shorting stock).

Every strategy starts with $1 of capital at the period start and is marked to market at each daily close.
Weekly options are sold at Monday's open and expire at the week's last close (cash-settled at intrinsic, which is
economically the same as assignment + rebuying). Options are priced with Black-Scholes:
  calls: IV = CALL_MULT x 20-day realized vol (cc1 calibration 0.92 on weekly OTM calls)
  puts:  IV = PUT_MULT x the same (skew; from cal7 / stress-tested)
  T > 3 months: IV = blend of 60-day realized and the long-run 90% (term structure)
Every option trade pays slippage: max(4% of the option price, 0.05% of the stock price) per share.
Cash earns a T-bill rate that changes by year. No taxes, no dividends.

Strategies:
  buy_hold            SOXL shares, forget
  cc_rule             shares + weekly calls at the 25/30/35 rule (roll up when open >= 90% of strike, roll down Mon-Wed)
  trend               SOXL when the SOX index closed above its 200-day average, else cash  (the bot's gate)
  trend_cc            trend + cc_rule calls while holding
  trend_wheel         trend_cc; when in cash, sell weekly cash-secured puts 35% below Monday's open
  collar              cc_rule + a monthly put 30% below (bought each 4 weeks) = crash insurance paid by calls
  trend_collar        trend + collar while holding
  pmcc                "poor man's covered call": 1-year call at 60% of price (deep in the money) instead of shares,
                      same share count, spare cash in T-bills; weekly calls at the rule; LEAPS rolled at 3 months left
  pmcc_trend          pmcc only above the 200-day line, else cash
  bull_put            weekly put credit spread 20%/35% below the open, risking 20% of equity each week
  trend_bull_put      bull_put only above the 200-day line, else cash
  condor              weekly iron condor: calls 30%/45% above + puts 25%/40% below, 20% of equity at risk per side
  regime_income       above the 200-day line: shares + cc_rule; below: cash + weekly bear call spreads 15%/30% above
                      risking 20% of equity
  decay_pair          short SOXL and short SOXS, 50% of equity each, rebalanced weekly, 10%/yr borrow fee
                      (research only: Robinhood Level 3 can't short stock)
  voltarget_cc        shares sized to 60% target volatility (min(1, 0.6/rv20)) + weekly calls on what is held
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)
CALL_MULT = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else 0.92
PUT_MULT = float(sys.argv[2]) if len(sys.argv) > 2 else 1.10
TAG = sys.argv[3] if len(sys.argv) > 3 else "base"
DBG = "dbg" in sys.argv
BLEND = False
R = 0.04
TBILL = {**{y: 0.001 for y in range(2010, 2016)}, 2016: 0.003, 2017: 0.009, 2018: 0.019, 2019: 0.021, 2020: 0.004,
         2021: 0.0005, 2022: 0.02, 2023: 0.051, 2024: 0.05, 2025: 0.042, 2026: 0.037}


def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, T, iv, kind):
    if T <= 1e-6:
        return max(0.0, S - K) if kind == "C" else max(0.0, K - S)
    iv = max(iv, 0.05)
    d1 = (math.log(S / K) + (R + iv * iv / 2) * T) / (iv * math.sqrt(T)); d2 = d1 - iv * math.sqrt(T)
    c = S * ncdf(d1) - K * math.exp(-R * T) * ncdf(d2)
    return c if kind == "C" else c - S + K * math.exp(-R * T)


def load():
    import yfinance as yf
    def get(t):
        x = yf.Ticker(t).history(start="2009-01-01", auto_adjust=True); x.index = x.index.tz_localize(None).normalize(); return x
    h = get("SOXL")
    s = get("SOXS")[["Open", "Close"]].rename(columns={"Open": "sOpen", "Close": "sClose"})
    sox = get("^SOX")["Close"].rename("sox")
    h = h.dropna(subset=["Open", "Close"]).join(s, how="left").join(sox, how="left")
    h[["sOpen", "sClose", "sox"]] = h[["sOpen", "sClose", "sox"]].ffill()
    h["sox200"] = h["sox"].rolling(200, min_periods=150).mean()
    lr = np.log(h["Close"]).diff()
    h["rv"] = (lr.rolling(20).std() * math.sqrt(252)).shift(1)      # known at today's open (no look-ahead)
    h["rv60"] = (lr.rolling(60).std() * math.sqrt(252)).shift(1)
    h["up"] = (h["sox"] > h["sox200"]).shift(1)          # yesterday's close decides today's open
    h = h.dropna(subset=["rv", "rv60", "sox200", "up"])
    h = h[h.index >= "2010-04-01"]
    h["wk"] = h.index.to_period("W-FRI")
    return h


class Book:
    def __init__(s, h):
        s.h = h; s.cash = 1.0; s.sh = 0.0; s.ssoxl = 0.0; s.ssoxs = 0.0; s.legs = []; s.trades = 0

    def iv(s, d, kind, S, K, T):
        r = s.h.at[d, "rv"]
        if BLEND:   # IV moves less than realized vol: 0.5 x rv20 + 0.45 (fits today's chain at rv 193% and cc1 at ~70%)
            r = 0.5 * r + 0.45
        if T > 0.25:
            r = 0.5 * s.h.at[d, "rv60"] + 0.5 * 0.90
            if BLEND:
                r = 0.25 * s.h.at[d, "rv60"] + 0.8   # 1-yr IV ~1.06 today (cal7), ~0.73 at rv60 70%
        return r * (CALL_MULT if kind == "C" else (PUT_MULT if K < S else CALL_MULT))

    def px(s, d, kind, S, K, exp):
        T = max((np.busday_count(d.date(), exp.date()) + (0.5 if exp >= d else 0)) / 252, 0)
        return bs(S, K, T, s.iv(d, kind, S, K, T), kind)

    def trade(s, d, kind, K, exp, qty, S, tag="cc"):
        """qty > 0 buys, < 0 sells (in shares). Pays slippage."""
        p = s.px(d, kind, S, K, exp)
        slip = min(max(0.04 * p, 0.0002 * S), 0.5 * p)   # half-spread: never more than half the price
        s.cash -= qty * p + abs(qty) * slip
        s.legs.append(dict(kind=kind, K=K, exp=exp, qty=qty, tag=tag)); s.trades += 1

    def close_leg(s, d, leg, S):
        p = s.px(d, leg["kind"], S, leg["K"], leg["exp"]); slip = min(max(0.04 * p, 0.0002 * S), 0.5 * p + 0.0002 * S)
        s.cash += leg["qty"] * p - abs(leg["qty"]) * slip
        s.legs.remove(leg); s.trades += 1

    def buy_shares(s, n, S): s.cash -= n * S * 1.0003; s.sh += n

    def sell_shares(s, n, S): s.cash += n * S * 0.9997; s.sh -= n

    def settle(s, d, S):
        for leg in [l for l in s.legs if l["exp"] == d]:
            iv = max(0.0, S - leg["K"]) if leg["kind"] == "C" else max(0.0, leg["K"] - S)
            s.cash += leg["qty"] * iv; s.legs.remove(leg)

    def value(s, d, S, SS):
        v = s.cash + s.sh * S - s.ssoxl * S - s.ssoxs * SS
        for l in s.legs:
            v += l["qty"] * s.px(d, l["kind"], S, l["K"], l["exp"])
        return v


def week_info(h):
    days = list(h.index); wk = h["wk"].to_numpy(); first, last = {}, {}
    for d, w in zip(days, wk):
        first.setdefault(w, d); last[w] = d
    weeks = sorted(first); prev_ret = {}
    for i, w in enumerate(weeks[1:], 1):
        p = weeks[i - 1]; prev_ret[w] = h.at[last[p], "Close"] / h.at[first[p], "Open"] - 1
    return days, wk, weeks, first, last, prev_ret


def run(h, name):
    days, wk, weeks, first, last, prev_ret = week_info(h)
    widx = {w: i for i, w in enumerate(weeks)}
    b = Book(h); eq = []
    rule = lambda w: 0.25 if prev_ret.get(w, 0) > 0.10 else 0.35 if prev_ret.get(w, 0) < -0.10 else 0.30
    month_put_exp = None
    for i, d in enumerate(days):
        o, c = h.at[d, "Open"], h.at[d, "Close"]; so, sc = h.at[d, "sOpen"], h.at[d, "sClose"]
        w = wk[i]; is_first = d == first[w]; exp = last[w]; up = bool(h.at[d, "up"])
        nxt_exp = last[weeks[widx[w] + 1]] if widx[w] + 1 < len(weeks) else None
        eqv = b.value(d, o, so)
        trend_names = name.startswith("trend") or name in ("regime_income", "pmcc_trend")
        want_long = up if trend_names else True
        VT = {"vt": 0.6, "vt_dip": 0.6, "voltarget_cc": 0.6, "vt50_cc": 0.5, "vt80_cc": 0.8, "vt_trend_cc": 0.6, "vt_cc_bp": 0.6, "vt_cc_dip": 0.6}
        if name in VT:
            want_long = up if name == "vt_trend_cc" else True
        # ---- position in the underlying (at the open) ----
        if name in ("buy_hold", "cc_rule", "collar", "trend", "trend_cc", "trend_wheel", "trend_collar", "regime_income") or name in VT:
            target = eqv / o if want_long else 0.0
            if name in VT and want_long:
                if is_first or b.sh == 0:
                    target = eqv / o * min(1.0, VT[name] / max(h.at[d, "rv"], 1e-3))
                else:
                    target = b.sh
            if name in ("buy_hold", "cc_rule", "collar") and b.sh > 0:
                target = b.sh  # buy once, hold
            if (target == 0 and b.sh > 0) or (target > 0 and b.sh == 0) or (name in VT and is_first and abs(target - b.sh) > 0.05 * max(b.sh, 1e-9)):
                for l in [l for l in b.legs if l["tag"] in ("cc", "csp")]:
                    b.close_leg(d, l, o)  # never leave a call uncovered / a put unsecured
                if target > b.sh:
                    b.buy_shares(target - b.sh, o)
                else:
                    b.sell_shares(b.sh - target, o)
        # ---- weekly short calls on shares held ----
        if name in ("cc_rule", "trend_cc", "trend_wheel", "collar", "trend_collar", "regime_income",
                    "pmcc", "pmcc_trend", "pmcc_vt") or (name in VT and name not in ("vt", "vt_dip")):
            covered = b.sh + sum(l["qty"] for l in b.legs if l["tag"] == "leaps" and l["exp"] > exp)
            pct = rule(w)
            shorts = [l for l in b.legs if l["tag"] == "cc"]
            for l in shorts:
                if o >= 0.9 * l["K"] and nxt_exp is not None and d != l["exp"]:   # roll up and out
                    b.close_leg(d, l, o); b.trade(d, "C", o * (1 + pct), nxt_exp, l["qty"], o)
                elif o * (1 + pct) < 0.95 * l["K"] and d.weekday() < 3 and d != l["exp"] and wk[i] == l["exp"].to_period("W-FRI"):
                    b.close_leg(d, l, o); b.trade(d, "C", o * (1 + pct), l["exp"], l["qty"], o)
            shorts = [l for l in b.legs if l["tag"] == "cc"]
            if is_first and not shorts and covered > 0 and b.px(d, "C", o, o * (1 + pct), exp) > 0.0006 * o:
                b.trade(d, "C", o * (1 + pct), exp, -covered, o)
        # ---- monthly protective put (collar) ----
        if name in ("collar", "trend_collar"):
            if b.sh > 0 and (month_put_exp is None or d > month_put_exp) and is_first and widx[w] + 3 < len(weeks):
                month_put_exp = last[weeks[widx[w] + 3]]
                b.trade(d, "P", o * 0.70, month_put_exp, b.sh, o, "prot")
            if b.sh == 0:
                for l in [l for l in b.legs if l["tag"] == "prot"]:
                    b.close_leg(d, l, o)
                month_put_exp = None
        # ---- trend wheel: cash-secured puts when out ----
        if name == "trend_wheel" and is_first and b.sh == 0:
            K = o * 0.65; b.trade(d, "P", K, exp, -(eqv / K), o, "csp")
        # ---- LEAPS (pmcc) ----
        if name in ("pmcc", "pmcc_trend", "pmcc_vt"):
            leaps = [l for l in b.legs if l["tag"] == "leaps"]
            if name == "pmcc_trend" and not up:
                for l in [l for l in b.legs if l["tag"] in ("leaps", "cc")]:
                    b.close_leg(d, l, o)
            else:
                need_roll = (not leaps) or (leaps and (leaps[0]["exp"] - d).days < 91)
                if need_roll and is_first and widx[w] + 52 < len(weeks):
                    for l in [l for l in b.legs if l["tag"] in ("leaps", "cc")]:
                        b.close_leg(d, l, o)
                    eqv = b.value(d, o, so)
                    sz = min(1.0, 0.6 / max(h.at[d, "rv"], 1e-3)) if name == "pmcc_vt" else 1.0
                    b.trade(d, "C", o * 0.60, last[weeks[widx[w] + 52]], sz * eqv / o, o, "leaps")
        # ---- spreads ----
        if is_first and name in ("bull_put", "trend_bull_put", "condor", "vt_cc_bp") or (is_first and name == "regime_income" and not up):
            risk = (0.10 if name == "vt_cc_bp" else 0.20) * eqv
            if name in ("bull_put", "condor", "vt_cc_bp") or (name == "trend_bull_put" and up):
                hi_k, lo_k = o * 0.80, o * 0.65; n = risk / (hi_k - lo_k)
                b.trade(d, "P", hi_k, exp, -n, o, "sp"); b.trade(d, "P", lo_k, exp, n, o, "sp")
            if name == "condor":
                lo_k, hi_k = o * 1.30, o * 1.45; n = risk / (hi_k - lo_k)
                b.trade(d, "C", lo_k, exp, -n, o, "sp"); b.trade(d, "C", hi_k, exp, n, o, "sp")
            if name == "regime_income":
                lo_k, hi_k = o * 1.15, o * 1.30; n = risk / (hi_k - lo_k)
                b.trade(d, "C", lo_k, exp, -n, o, "sp"); b.trade(d, "C", hi_k, exp, n, o, "sp")
        # ---- crash-rebound calls: after a 50%+ fall from the 60-day high, 5% of equity in 3-month 10%-OTM calls ----
        if name in ("vt_cc_dip", "vt_dip") and is_first and widx[w] + 13 < len(weeks):
            hi60 = h["Close"].loc[:d].iloc[:-1].tail(60).max()
            if o <= 0.5 * hi60 and not [l for l in b.legs if l["tag"] == "dip"]:
                K = o * 1.10; e13 = last[weeks[widx[w] + 13]]
                p = b.px(d, "C", o, K, e13)
                if p > 0:
                    b.trade(d, "C", K, e13, 0.05 * eqv / p, o, "dip")
        # ---- decay pair ----
        if name == "decay_pair" and is_first:
            eqv = b.value(d, o, so)
            # rebalance both shorts to 50% of equity (short proceeds land in cash)
            b.cash += (eqv * 0.5 / o - b.ssoxl) * o; b.ssoxl = eqv * 0.5 / o
            b.cash += (eqv * 0.5 / so - b.ssoxs) * so; b.ssoxs = eqv * 0.5 / so
            b.cash -= 0.0006 * eqv  # trading cost
        # ---- close: settle expiries, interest, borrow ----
        b.settle(d, c)
        rate = TBILL.get(d.year, 0.03) / 252
        b.cash += max(b.cash, 0) * rate
        if name == "decay_pair":
            b.cash -= (b.ssoxl * c + b.ssoxs * sc) * 0.10 / 252
        v = b.value(d, c, sc)
        if name == "collar" and DBG and pd.Timestamp("2026-09-01") <= d <= pd.Timestamp("2026-11-30"):
            print(f"DBG {d.date()} o={o:.2f} c={c:.2f} sh={b.sh:.3f} cash={b.cash:.2f} v={v:.2f} legs=" +
                  "; ".join(f"{l['tag']} {l['kind']} K={l['K']:.2f} {l['exp'].date()} q={l['qty']:.3f}" for l in b.legs))
        eq.append(v)
        if v <= 0:
            eq += [0.0] * (len(days) - i - 1); break
    return pd.Series(eq, index=days[:len(eq)]), b.trades


def stats(e):
    e = e[e > 0] if (e > 0).all() else e
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    final = e.iloc[-1]
    cagr = final ** (1 / yrs) - 1 if final > 0 else -1.0
    r = e.pct_change().dropna()
    dd = (e / e.cummax() - 1).min()
    yr = e.resample("YE").last(); yr = pd.concat([pd.Series([1.0], index=[e.index[0]]), yr]).pct_change().dropna()
    sharpe = r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else 0
    return dict(cagr=cagr, maxdd=dd, sharpe=sharpe, worst_year=yr.min(), final=final,
                years_up=int((yr > 0).sum()), years=int(len(yr)))


NAMES = ["buy_hold", "cc_rule", "trend", "trend_cc", "trend_wheel", "collar", "trend_collar", "pmcc", "pmcc_trend",
         "pmcc_vt", "bull_put", "trend_bull_put", "condor", "regime_income", "decay_pair", "voltarget_cc", "vt50_cc",
         "vt80_cc", "vt_trend_cc", "vt_cc_bp", "vt_cc_dip", "vt", "vt_dip"]
def main(H):
    global CALL_MULT, PUT_MULT, TAG
    print(f"data {H.index[0].date()} .. {H.index[-1].date()}  CALL_MULT={CALL_MULT} PUT_MULT={PUT_MULT} BLEND={BLEND}")
    res = {}
    for since in ("2010", "2020", "2024"):
        hh = H[H.index >= f"{since}-01-01"]
        print(f"\n== since {since} ({hh.index[0].date()})")
        print(f"{'strategy':16s} {'CAGR':>8s} {'maxDD':>7s} {'Sharpe':>6s} {'worstYr':>8s} {'x$1':>9s} {'up yrs':>7s} trades")
        for n in NAMES:
            e, tr = run(hh, n)
            s = stats(e); s["trades"] = tr; res[f"{since}|{n}"] = s
            print(f"{n:16s} {s['cagr']:8.1%} {s['maxdd']:7.1%} {s['sharpe']:6.2f} {s['worst_year']:8.1%} {s['final']:9.2f} "
                  f"{s['years_up']:>3d}/{s['years']:<3d} {tr}")
            if since == "2010":
                e.resample("W").last().to_csv(OUT / f"cc7_eq_{TAG}_{n}.csv")
                ew = e.resample("W").last(); r3 = ((ew.shift(-156) / ew) ** (1 / 3) - 1).dropna()
                res[f"roll3|{n}"] = dict(p_over20=float((r3 > 0.20).mean()), median=float(r3.median()),
                                         p5=float(r3.quantile(0.05)), p_loss=float((r3 < 0).mean()))
    print("\n== rolling 3-year CAGR (all weekly start dates 2010-2023)")
    print(f"{'strategy':16s} {'>20%/yr':>8s} {'median':>7s} {'worst5%':>8s} {'lost$':>6s}")
    for n in NAMES:
        q = res.get(f"roll3|{n}")
        if q:
            print(f"{n:16s} {q['p_over20']:8.0%} {q['median']:7.1%} {q['p5']:8.1%} {q['p_loss']:6.0%}")
    (OUT / f"cc7_{TAG}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    H = load()
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        for CALL_MULT, PUT_MULT, TAG, BLEND in ((0.75, 1.30, "blend", True), (0.92, 1.10, "base", False),
                                                (0.60, 1.00, "lowprem", False)):
            main(H)
    else:
        main(H)
