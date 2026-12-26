"""Nightly signal tracker: does each indicator still predict SOXL?

Every night, whether or not the bot traded, for every tracked indicator we measure its rank correlation (IC)
with SOXL's NEXT-day and NEXT-5-day return over three windows:
  all history since 2010 (is it real?), the last 250 trading days (does it still work?), the last 60 (is it changing?).
|t| = |IC| * sqrt(n) ~ significance (2 = about 95% confidence).
Changes worth knowing (sign flips, newly significant, faded) go to the learning log.
Weights: an indicator earns weight only when it is significant in BOTH the full history and the last year with the
same sign (weight = mean IC, else 0). The composite is tracked here as evidence; it trades only after it beats the
current champions in the walk-forward tournament (research/lab18).
Writes state/signal_ic.json and reports/signal_tracker.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import REPORTS, STATE, log_learning, now_et, read_json, write_json
from .tournament import load_market

WINDOWS = {"all": None, "1y": 250, "3m": 60}


def indicators(df, R, f) -> pd.DataFrame:
    c = f["c"]
    X = pd.DataFrame(index=R.index)
    X["SOX vs 50-day avg"] = c / f["sma50"] - 1
    X["SOX vs 200-day avg"] = c / f["sma200"] - 1
    X["5-day momentum"] = f["mom5"]
    X["20-day momentum"] = f["mom20"]
    X["60-day momentum"] = f["mom60"]
    X["RSI(2)"] = f["rsi2"]
    X["RSI(14)"] = f["rsi14"]
    X["20-day volatility"] = f["vol20"]
    X["VIX level"] = f["vix"]
    X["VIX 5-day change"] = f["vix"] / f["vix"].shift(5) - 1
    if "macd12_26" in f:
        X["MACD histogram"] = (f["macd12_26"] - f["macdsig12_26_9"]) / c
        X["OBV vs 50-day avg"] = np.sign(f["obv"] - f["obv_ma50"])
        X["Chaikin money flow (20)"] = f["cmf20"]
        X["Money flow index (14)"] = f["mfi14"]
        X["Volume surge (vs 20d)"] = f["vratio20"]
    X["Overnight gap (SOXL)"] = R["on_bull"]
    X["Day return (SOXL)"] = R["r_bull"]
    # calendar (research month1/month2, Dec 12 2026): Oct-Feb was the only seasonal window that held out of sample;
    # Mar/Apr/Jun/Sep were the weak months on SOXL and/or SOX. Month of the NEXT day (the one being predicted).
    nm = pd.Series((X.index + pd.offsets.BDay(1)).month, index=X.index)
    X["Winter window (Oct-Feb)"] = nm.isin([10, 11, 12, 1, 2]).astype(float)
    X["Weak month (Mar/Apr/Jun/Sep)"] = nm.isin([3, 4, 6, 9]).astype(float)
    # live-only: options flow (trader/flow_watch.py), starts Dec 2026
    try:
        fw = pd.read_csv(STATE / "flow_watch.csv", index_col=0, parse_dates=True)
        X["Unusual call buying (live)"] = fw["unusual"].reindex(X.index)
        X["Call $ vs 20-day avg (live)"] = (fw["call_dv"] / fw["call_avg20"]).reindex(X.index)
    except Exception:
        pass
    # live-only: Claude news score (daily mean), starts when the bot started reading news
    try:
        n = pd.read_csv(STATE / "news.csv")
        n["d"] = pd.to_datetime(n["ts"].str[:10])
        X["News score (Claude)"] = n.groupby("d")["score"].mean().reindex(X.index)
    except Exception:
        pass
    return X


def ic_table(X: pd.DataFrame, R) -> pd.DataFrame:
    y1 = R["r_bull"].shift(-1)
    y5 = (1 + R["r_bull"]).rolling(5).apply(np.prod, raw=True).shift(-5) - 1
    rows = []
    for col in X:
        row = {"indicator": col}
        for tag, y in (("1d", y1), ("5d", y5)):
            for w, n in WINDOWS.items():
                d = pd.concat([X[col], y], axis=1).dropna()
                if n:
                    d = d.tail(n)
                ic = d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank()) if len(d) > 20 else np.nan
                eff = len(d) / (5 if tag == "5d" else 1)  # overlapping 5-day windows: fewer independent obs
                row[f"ic_{tag}_{w}"] = ic
                row[f"t_{tag}_{w}"] = ic * np.sqrt(eff) if pd.notna(ic) else np.nan
                row[f"n_{w}"] = len(d)
        rows.append(row)
    T = pd.DataFrame(rows).set_index("indicator")
    # evidence-based weight on the next-day horizon
    ok = (T["t_1d_all"].abs() > 2) & (T["t_1d_1y"].abs() > 1.5) & (np.sign(T["ic_1d_all"]) == np.sign(T["ic_1d_1y"]))
    T["weight"] = np.where(ok, (T["ic_1d_all"] + T["ic_1d_1y"]) / 2, 0.0)
    return T


def composite_now(X, T) -> dict:
    w = T["weight"]
    w = w[w != 0]
    if not len(w):
        return {"score": 0.0, "used": []}
    z = (X[w.index] - X[w.index].rolling(250).mean()) / X[w.index].rolling(250).std()
    s = float((z.iloc[-1].fillna(0) * w).sum() / w.abs().sum())
    return {"score": s, "used": list(w.index)}


def run() -> dict:
    df, R, f = load_market()
    prev_date = read_json(STATE / "signal_ic.json", {}).get("date")
    if prev_date and str(R.index[-1].date()) < prev_date:  # stale data: don't flip weights backwards
        print(f"[signal_tracker] data through {R.index[-1].date()} is older than {prev_date}; skipping")
        return read_json(STATE / "signal_ic.json", {})
    X = indicators(df, R, f)
    T = ic_table(X, R)
    prev = read_json(STATE / "signal_ic.json", {}).get("table", {})
    changes = []
    for ind, r in T.iterrows():
        p = prev.get(ind)
        if not p:
            continue
        t_now, t_old = r["t_1d_1y"], p.get("t_1d_1y")
        if t_old is None or pd.isna(t_now):
            continue
        if abs(t_now) > 2 and abs(t_old) <= 2:
            changes.append(f"{ind} became significant over the last year (IC {r['ic_1d_1y']:+.3f}, t {t_now:+.1f})")
        elif abs(t_now) <= 1.5 and abs(t_old) > 2:
            changes.append(f"{ind} faded over the last year (t {t_old:+.1f} -> {t_now:+.1f})")
        if np.sign(t_now) != np.sign(t_old) and abs(t_now) > 2:
            changes.append(f"{ind} flipped direction (t {t_old:+.1f} -> {t_now:+.1f})")
        if (p.get("weight", 0) == 0) != (r["weight"] == 0):
            changes.append(f"{ind} weight {p.get('weight', 0):+.3f} -> {r['weight']:+.3f}")
    comp = composite_now(X, T)
    latest = X.iloc[-1].to_dict()
    out = {"date": str(R.index[-1].date()), "updated": now_et().isoformat(timespec="seconds"),
           "composite": comp, "latest_values": latest,
           "table": {k: {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in T.iterrows()}}
    write_json(STATE / "signal_ic.json", out)
    for ch in changes:
        log_learning("signal", ch)
    S = T.sort_values("t_1d_1y", key=lambda s: s.abs(), ascending=False)
    L = [f"# Signal tracker — {out['date']}", "",
         "Rank correlation (IC) of each indicator with SOXL's next-day / next-5-day return. "
         "|t| > 2 = statistically meaningful. Weight is non-zero only when the full history and the last year agree.", "",
         f"Composite (weighted) reading today: {comp['score']:+.2f}  (uses: {', '.join(comp['used']) or 'none yet'})", "",
         "| Indicator | Today | IC next day: all / 1y / 3m | t (all, 1y) | IC next 5 days: all / 1y | Weight |",
         "|---|---|---|---|---|---|"]
    for ind, r in S.iterrows():
        v = latest.get(ind)
        L.append(f"| {ind} | {v:.3g} | {r['ic_1d_all']:+.3f} / {r['ic_1d_1y']:+.3f} / {r['ic_1d_3m']:+.3f} | "
                 f"{r['t_1d_all']:+.1f}, {r['t_1d_1y']:+.1f} | {r['ic_5d_all']:+.3f} / {r['ic_5d_1y']:+.3f} | {r['weight']:+.3f} |"
                 if v is not None and pd.notna(v) and pd.notna(r['ic_1d_all']) else
                 f"| {ind} | n/a | {r['ic_1d_all']:+.3f} / {r['ic_1d_1y']:+.3f} / {r['ic_1d_3m']:+.3f} | | | {r['weight']:+.3f} |")
    if changes:
        L += ["", "## Changes since last night", *[f"- {c}" for c in changes]]
    (REPORTS / "signal_tracker.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return out
