"""Lab 17: does trading outside 9:30-16:00 ET help? (after-hours 16:00-20:00, pre-market 04:00-09:30)

Positions = the live method (yearly walk-forward top-3 families: daily leg + overnight-only leg, long SOXL),
same as lab16. SOXL prices come from Alpaca 30-minute SIP bars incl. extended hours (2016+).
Every variant keeps the live open-gap rule (sell all at the open if SOXL opens >=15% below the close).

Two questions, kept separate:
  A. Is the extended-hours price INFORMATIVE?  (diagnostics: where the overnight move happens, does it predict the day)
  B. Does TRADING in extended hours beat acting on the same signal at the 9:30 open?
     -> each signal rule is run twice: executed in extended hours ("ext") vs at the next open ("open").
Extended-hours fills pay COST + EXT_SLIP (wider spreads). Same-day buy+sell counts as a day trade
(<$25k accounts: max 3 per 5 days), reported per rule.
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, volume  # noqa: E402
from lab import FAMILIES, stats  # noqa: E402

COST = lab.COST
EXT_SLIP = 0.0015     # extra cost per extended-hours fill (config: slippage_bps_extended 15)
GAP = 0.15            # live open-gap rule
ET = "America/New_York"


# ---------------------------------------------------------------- data
def fetch_30m(symbol="SOXL", start="2016-01-01"):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    end = datetime.now(timezone.utc) - timedelta(minutes=16)
    parts, feed_used = [], None
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            a = pd.Timestamp(start, tz="UTC")
            parts = []
            while a < end:
                b = min(a + pd.DateOffset(years=1), pd.Timestamp(end))
                req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame(30, TimeFrameUnit.Minute),
                                       start=a.to_pydatetime(), end=b.to_pydatetime(), adjustment=Adjustment.ALL, feed=feed)
                d = c.get_stock_bars(req).df
                if len(d):
                    parts.append(d.xs(symbol, level=0))
                a = b
            feed_used = feed.value
            break
        except Exception as e:
            print(f"[lab17] {feed} failed: {e}")
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index = df.index.tz_convert(ET)
    print(f"[lab17] {symbol}: {len(df)} 30-min bars via {feed_used}, {df.index[0]} -> {df.index[-1]}")
    return df, feed_used


def daily_points(b: pd.DataFrame) -> pd.DataFrame:
    """Per trading date: regular open/close and extended-hours prices at check times."""
    b = b.copy()
    b["date"] = b.index.tz_localize(None).normalize()
    b["m"] = b.index.hour * 60 + b.index.minute          # bar START minute (ET)
    rows = {}
    for d, g in b.groupby("date"):
        reg = g[(g.m >= 570) & (g.m < 960)]
        if reg.empty:
            continue
        o = reg[reg.m == 570]
        r = {"O": float(o.open.iloc[0]) if len(o) else float(reg.open.iloc[0]), "C": float(reg.close.iloc[-1])}
        post = g[g.m >= 960]
        for name, end_m in (("P17", 1020), ("P18", 1080), ("P1930", 1170), ("P20", 1200)):
            x = post[post.m + 30 <= end_m]
            r[name] = float(x.close.iloc[-1]) if len(x) else np.nan   # nan = no trade yet (filled with C below)
        pre = g[(g.m >= 240) & (g.m < 570)]
        x = pre[pre.m + 30 <= 540]                                     # bars ending by 09:00
        r["PM"] = float(x.close.iloc[-1]) if len(x) else np.nan
        x = pre[pre.m + 30 <= 570]
        r["PM_last"] = float(x.close.iloc[-1]) if len(x) else np.nan
        r["pre_vol"] = float(pre.volume.sum()); r["post_vol"] = float(post.volume.sum())
        rows[d] = r
    P = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    for k in ("P17", "P18", "P1930", "P20"):          # no after-hours trade yet -> price unchanged from the close
        P[k] = P[k].fillna(P["C"])
    prev_late = P["P20"].shift(1)
    P["PM"] = P["PM"].fillna(prev_late)               # no pre-market trade by 9:00 -> last after-hours price
    P["PM_last"] = P["PM_last"].fillna(P["PM"])
    return P


# ---------------------------------------------------------------- positions (same as lab16, real 2013+ era)
def live_positions():
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    R = R0[R0.index >= "2010-03-12"]
    f = {k: v.reindex(R.index) for k, v in f0.items()}
    fams = {**FAMILIES, **lab8.VB}
    cache = lab5.build(f, R, fams, overnight=True)
    pos = {}
    for k in cache:
        fam, cfg = k.split("|", 1)
        fn = lab2.s_overnight if fam == "overnight" else fams[fam][0]
        prm = {a: (float(b) if "." in b else int(b)) for a, b in (kv.split("=") for kv in cfg.split(","))}
        pos[k] = fn(f, **prm).reindex(R.index).fillna(0)
    _, picks = lab2.wf_meta(cache, R, list(range(2013, 2027)), "topk_families", 3, train_start="2010-03-12")
    daily, on = lab8.portfolio_positions(pos, picks, R.index)
    return daily.clip(0, 1), on.clip(0, 1), R["rf"]


# ---------------------------------------------------------------- simulator
def simulate(P, D, Q, rf, rule: dict):
    """rule keys (all optional):
       on_exit: 'open' (live) | 'pm' (sell overnight leg at 09:00 pre-market) | 'post' (sell it at 19:30 after-hours)
       post_stop: (x, check, exec)  if after-hours price at check <= C*(1-x): sell all; exec 'ext' (then) | 'open'
       pm_stop:   (x, exec)         if 09:00 pre-market <= C*(1-x): sell all; exec 'ext' | 'open'
       pm_take:   (x, exec, what)   if 09:00 pre-market >= C*(1+x): sell 'on' leg or 'all'; exec 'ext' | 'open'
    """
    idx = P.index; n = len(idx)
    C, O, PM = P.C.values, P.O.values, P.PM.values
    Dv, Qv, rfv = D.values, Q.values, rf.values
    E = 1.0; eq = np.ones(n)
    ud = Dv[0] * E / C[0]; uq = Qv[0] * E / C[0]; cash = E - (ud + uq) * C[0]
    n_ext = n_dt = n_sig = 0
    bought_today = True

    def sell(u, px, ext):
        nonlocal cash
        cash += u * px * (1 - COST - (EXT_SLIP if ext else 0.0))

    for t in range(1, n):
        c0 = C[t - 1]
        # ---- after-hours of day t-1
        if rule.get("on_exit") == "post" and uq > 0:
            sell(uq, P["P1930"].iat[t - 1], True); uq = 0.0; n_ext += 1; n_dt += bought_today
        pending_open_sell_all = False
        if "post_stop" in rule and (ud + uq) > 0:
            x, chk, ex = rule["post_stop"]
            if P[chk].iat[t - 1] <= c0 * (1 - x):
                n_sig += 1
                if ex == "ext":
                    sell(ud + uq, P[chk].iat[t - 1], True); ud = uq = 0.0; n_ext += 1; n_dt += bought_today
                else:
                    pending_open_sell_all = True
        # ---- pre-market of day t (09:00)
        pm = PM[t]
        if "pm_stop" in rule and (ud + uq) > 0:
            x, ex = rule["pm_stop"]
            if pm <= c0 * (1 - x):
                n_sig += 1
                if ex == "ext":
                    sell(ud + uq, pm, True); ud = uq = 0.0; n_ext += 1
                else:
                    pending_open_sell_all = True
        if "pm_take" in rule and (ud + uq) > 0:
            x, ex, what = rule["pm_take"]
            if pm >= c0 * (1 + x):
                n_sig += 1
                if ex == "ext":
                    if what == "all":
                        sell(ud + uq, pm, True); ud = uq = 0.0
                    else:
                        sell(uq, pm, True); uq = 0.0
                    n_ext += 1
                elif what == "all":
                    pending_open_sell_all = True
        if rule.get("on_exit") == "pm" and uq > 0:
            sell(uq, pm, True); uq = 0.0; n_ext += 1
        # ---- 9:30 open
        o = O[t]
        if (ud + uq) > 0 and (o <= c0 * (1 - GAP) or pending_open_sell_all):
            sell(ud + uq, o, False); ud = uq = 0.0
        if uq > 0:                                  # live: overnight leg leaves at the open
            sell(uq, o, False); uq = 0.0
        # ---- close: mark, interest, rebalance to the strategies' target
        c = C[t]
        cash *= (1 + rfv[t]) if cash > 0 else 1.0
        E = cash + (ud + uq) * c
        eq[t] = E
        tgt_d, tgt_q = Dv[t] * E / c, Qv[t] * E / c
        dtot = (tgt_d + tgt_q) - (ud + uq)
        cash -= dtot * c + abs(dtot) * c * COST
        bought_today = dtot > 1e-12
        ud, uq = tgt_d, tgt_q
    r = pd.Series(eq, index=idx).pct_change().fillna(0)
    return r, {"signals": n_sig, "ext_trades": n_ext, "day_trades": n_dt}


# ---------------------------------------------------------------- diagnostics
def diagnostics(P, L):
    c_prev = P.C.shift(1)
    post = P.P20 / P.C - 1                          # 16:00 -> 20:00 same day
    night_pre = P.O / P.P20.shift(1) - 1            # 20:00 -> next 09:30 (incl. pre-market)
    pm_gap = P.PM / c_prev - 1                      # close -> next 09:00 pre-market
    on_total = P.O / c_prev - 1
    intraday = P.C / P.O - 1
    d = pd.DataFrame({"post": post.shift(1), "night_pre": night_pre, "pm_gap": pm_gap, "on": on_total, "id": intraday}).dropna()
    L += ["## A. Is after-hours / pre-market price informative? (SOXL, 2016–2026)", "",
          f"Days: {len(d)}. Close→open move split: after-hours (16:00–20:00) mean {d.post.mean():+.3%}/day, "
          f"20:00→open mean {d.night_pre.mean():+.3%}/day; total overnight {d.on.mean():+.3%}/day; open→close {d.id.mean():+.3%}/day.",
          f"Share of overnight variance that has already happened by 20:00: {d.post.var() / d.on.var():.0%}; "
          f"by 09:00 pre-market: {(d.pm_gap.corr(d.on)) ** 2:.0%} (R² of 9:00 gap vs full gap).", "",
          "Does the after-hours / pre-market move predict the regular session (open→close)?", "",
          "| Signal bucket | days | next open→close mean | % up |", "|---|---|---|---|"]
    for lab_, m in [("after-hours ≤ −3%", d.post <= -0.03), ("after-hours −3%…+3%", d.post.abs() < 0.03), ("after-hours ≥ +3%", d.post >= 0.03),
                    ("9:00 gap ≤ −5%", d.pm_gap <= -0.05), ("9:00 gap −5%…−2%", (d.pm_gap > -0.05) & (d.pm_gap <= -0.02)),
                    ("9:00 gap ±2%", d.pm_gap.abs() < 0.02), ("9:00 gap +2%…+5%", (d.pm_gap >= 0.02) & (d.pm_gap < 0.05)),
                    ("9:00 gap ≥ +5%", d.pm_gap >= 0.05)]:
        x = d.id[m]
        if len(x):
            L.append(f"| {lab_} | {len(x)} | {x.mean():+.2%} | {(x > 0).mean():.0%} |")
    L += ["", f"Correlations: after-hours vs next open→close {d.post.corr(d.id):+.3f}; 9:00 gap vs open→close {d.pm_gap.corr(d.id):+.3f}; "
          f"9:00 gap vs 9:00→open {d.pm_gap.corr(P.O / P.PM - 1):+.3f}.", ""]
    return {"days": len(d), "post_mean": d.post.mean(), "on_mean": d.on.mean(), "id_mean": d.id.mean(),
            "corr_post_id": d.post.corr(d.id), "corr_pm_id": d.pm_gap.corr(d.id)}


# ---------------------------------------------------------------- main
def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    bars, feed = fetch_30m("SOXL")
    P = daily_points(bars)
    D, Q, rf = live_positions()
    common = P.index.intersection(D.index)
    P, D, Q, rf = P.loc[common], D.loc[common], Q.loc[common], rf.loc[common]
    P.to_csv(out / "lab17_soxl_points.csv")
    L = ["# Lab 17 — trading outside 9:30–16:00: does it help?", "",
         f"SOXL 30-min bars from Alpaca ({feed}), {P.index[0].date()} → {P.index[-1].date()}, {len(P)} trading days. "
         f"Positions = live method (walk-forward top-3 yearly picks). Extended-hours fills pay +{EXT_SLIP:.2%} extra.", ""]
    diag = diagnostics(P, L)

    base_r, base_k = simulate(P, D, Q, rf, {})
    periods = [("2016–2026", "2016-01-01", "2100-01-01"), ("2016–2020", "2016-01-01", "2021-01-01"), ("2021–2026", "2021-01-01", "2100-01-01")]
    def st(r, a, b):
        return stats(r[(r.index >= a) & (r.index < b)])
    bs = {p: st(base_r, a, b) for p, a, b in periods}
    L += ["## B. Trading in extended hours vs acting at the 9:30 open", "",
          "Current bot (regular hours only): " + " · ".join(f"{p}: CAGR {bs[p]['cagr']:+.1%}, MaxDD {bs[p]['maxdd']:.0%}, Sharpe {bs[p]['sharpe']:.2f}" for p, _, _ in periods), "",
          "| Rule | Executed | CAGR 16–26 | MaxDD | Sharpe | CAGR 16–20 | CAGR 21–26 | signals | ext trades | day trades |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    rules = [("Overnight leg: sell at 09:00 pre-market (not 9:30)", "ext", {"on_exit": "pm"}),
             ("Overnight leg: sell at 19:30 after-hours", "ext", {"on_exit": "post"})]
    for x in (0.03, 0.05, 0.08):
        for chk in ("P17", "P1930"):
            for ex in ("ext", "open"):
                rules.append((f"After-hours stop: {chk[1:3]}:{chk[3:] or '00'} price ≤ −{x:.0%} → sell all", ex, {"post_stop": (x, chk, ex)}))
    for x in (0.03, 0.05, 0.08, 0.10):
        for ex in ("ext", "open"):
            rules.append((f"Pre-market stop: 09:00 ≤ −{x:.0%} → sell all", ex, {"pm_stop": (x, ex)}))
    for x in (0.03, 0.05):
        for what in ("on", "all"):
            for ex in (("ext", "open") if what == "all" else ("ext",)):
                rules.append((f"Pre-market take-profit: 09:00 ≥ +{x:.0%} → sell {'overnight leg' if what == 'on' else 'all'}", ex, {"pm_take": (x, ex, what)}))
    res = []
    for name, ex, rule in rules:
        r, k = simulate(P, D, Q, rf, rule)
        s = {p: st(r, a, b) for p, a, b in periods}
        full = s["2016–2026"]; b0 = bs["2016–2026"]
        win = full["cagr"] > b0["cagr"] and full["sharpe"] >= b0["sharpe"] and full["maxdd"] >= b0["maxdd"] - 0.01
        robust = win and all(s[p]["cagr"] >= bs[p]["cagr"] for p in ("2016–2020", "2021–2026"))
        mark = " ✅" if robust else (" ☑️" if win else "")
        L.append(f"| {name} | {'extended hours' if ex == 'ext' else '9:30 open'} | {full['cagr']:+.1%}{mark} | {full['maxdd']:.0%} | "
                 f"{full['sharpe']:.2f} | {s['2016–2020']['cagr']:+.1%} | {s['2021–2026']['cagr']:+.1%} | {k['signals']} | {k['ext_trades']} | {k['day_trades']} |")
        res.append({"rule": name, "exec": ex, "cfg": {kk: list(v) if isinstance(v, tuple) else v for kk, v in rule.items()},
                    "full": full, "p1": s["2016–2020"], "p2": s["2021–2026"], "counts": k, "beats_base": win, "robust": robust})
    L += ["", "✅ = beats the current bot on CAGR, Sharpe and drawdown over 2016–26 AND on CAGR in both halves. "
          "☑️ = beats it over the full period only.", ""]
    # verdict: best ext vs its own 'open' twin
    pairs = {}
    for x in res:
        pairs.setdefault(x["rule"], {})[x["exec"]] = x
    edge = []
    for name, d in pairs.items():
        if "ext" in d and "open" in d:
            edge.append((name, d["ext"]["full"]["cagr"] - d["open"]["full"]["cagr"], d["ext"]["full"]["maxdd"] - d["open"]["full"]["maxdd"]))
    if edge:
        L += ["## Same signal, extended hours minus 9:30 open", "", "| Rule | CAGR gain from trading early | MaxDD change |", "|---|---|---|"]
        L += [f"| {n} | {g:+.1%} | {dd:+.0%} |" for n, g, dd in sorted(edge, key=lambda e: -e[1])]
        L.append("")
    best = max(res, key=lambda x: (x["robust"], x["full"]["sharpe"] + 0.5 * x["full"]["calmar"]))
    L += ["## Verdict", "", f"Best rule: **{best['rule']}** ({'extended hours' if best['exec'] == 'ext' else '9:30 open'}) — "
          f"CAGR {best['full']['cagr']:+.1%} vs {bs['2016–2026']['cagr']:+.1%}, MaxDD {best['full']['maxdd']:.0%} vs {bs['2016–2026']['maxdd']:.0%}, "
          f"robust in both halves: {best['robust']}.", ""]
    text = "\n".join(L) + "\n"
    print(text)
    (out / "lab17_summary.md").write_text(text)
    (out / "lab17.json").write_text(json.dumps({"feed": feed, "base": bs, "diag": diag, "results": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
