"""CC2: backtest of Santosh's weekly covered-call routine on SOXL (2010-2026, real daily prices).

Rules (his words):
  * Monday (first trading day of the week): sell calls 45% above Monday's open, expiring that Friday.
  * If SOXL falls: at a later day's open, roll DOWN (same expiry) to 45% above that day's open (always a credit).
  * If any day's open comes within 10% of the strike (open >= 0.9 x strike): roll diagonally UP-AND-OUT to next
    week's expiry, as close as possible to 45% above that day's open while not paying a debit.
  * Assigned = on expiry day the close is above the strike.
Option prices: Black-Scholes with IV = 0.92 x 20-day realized vol (the real-quote calibration from cc1), $0.05 tick,
strikes rounded to $0.50 (under $50) or $1. Early assignment ignored.
Variants: full routine; 45% with no rolling; 45% + roll-down only; 45% + roll-up only.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)
IV_MULT, R = 0.92, 0.04


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def call(S, K, T, iv):
    if T <= 1e-6:
        return max(0.0, S - K)
    d1 = (math.log(S / K) + (R + iv * iv / 2) * T) / (iv * math.sqrt(T))
    return S * ncdf(d1) - K * math.exp(-R * T) * ncdf(d1 - iv * math.sqrt(T))


def rnd(K, up=True):
    step = 0.5 if K < 50 else 1.0
    return (math.ceil if up else math.floor)(K / step - 1e-9) * step


def load():
    import yfinance as yf
    h = yf.Ticker("SOXL").history(start="2010-03-01", auto_adjust=True)
    h.index = h.index.tz_localize(None)
    h["rv"] = np.log(h["Close"]).diff().rolling(20).std() * math.sqrt(252)
    h = h.dropna(subset=["rv"])
    h["wk"] = h.index.to_period("W-FRI")
    return h


def simulate(h, roll_down=True, roll_up=True, pct=0.45, near=0.10):
    days = list(h.index)
    wk = h["wk"].to_numpy()
    last_of_week = {w: d for d, w in zip(days, wk)}            # expiry day = last trading day of each week
    weeks = sorted(set(wk))
    nxt = {w: weeks[i + 1] for i, w in enumerate(weeks[:-1])}
    pos = None  # dict(K, exp_week)
    stats = dict(weeks_sold=0, assigned=0, roll_up=0, roll_down=0, premium=0.0, giveup=0.0, debit_rolls=0,
                 assigned_dates=[])
    prem_by_year = {}
    for i, d in enumerate(days):
        row = h.loc[d]; o, c, iv = row["Open"], row["Close"], row["rv"] * IV_MULT
        w = wk[i]
        first_of_week = i == 0 or wk[i - 1] != w
        if pos is None and first_of_week:
            K = rnd(o * (1 + pct))
            T = (np.busday_count(d.date(), last_of_week[w].date()) + 0.5) / 252
            p = call(o, K, T, iv)
            pos = dict(K=K, w=w); stats["weeks_sold"] += 1; stats["premium"] += p / o
            prem_by_year[d.year] = prem_by_year.get(d.year, 0) + p / o
        elif pos is not None:
            exp_d = last_of_week[pos["w"]]
            T_old = (np.busday_count(d.date(), exp_d.date()) + 0.5) / 252
            if roll_up and o >= (1 - near) * pos["K"] and pos["w"] in nxt:
                buy = call(o, pos["K"], T_old, iv)
                w2 = nxt[pos["w"]]
                T2 = (np.busday_count(d.date(), last_of_week[w2].date()) + 0.5) / 252
                K2 = rnd(o * (1 + pct))
                while K2 > pos["K"] and call(o, K2, T2, iv) < buy:   # highest strike <= 45% line that is not a debit
                    K2 = rnd(K2 - (0.5 if K2 < 50 else 1.0), up=False)
                if K2 <= pos["K"]:
                    K2 = pos["K"]  # can't improve without a debit: roll out at the same strike
                sell = call(o, K2, T2, iv)
                if sell < buy:
                    stats["debit_rolls"] += 1
                stats["premium"] += (sell - buy) / o
                pos = dict(K=K2, w=w2); stats["roll_up"] += 1
            elif roll_down and rnd(o * (1 + pct)) < pos["K"] and d != exp_d:
                Kd = rnd(o * (1 + pct))
                stats["premium"] += (call(o, Kd, T_old, iv) - call(o, pos["K"], T_old, iv)) / o
                pos["K"] = Kd; stats["roll_down"] += 1
        if pos is not None and d == last_of_week[pos["w"]]:
            if c > pos["K"]:
                stats["assigned"] += 1; stats["giveup"] += (c - pos["K"]) / c
                stats["assigned_dates"].append(f"{d.date()} close {c:.2f} > strike {pos['K']:.2f}")
            pos = None
    n = stats["weeks_sold"]
    stats["assign_rate_per_sale"] = stats["assigned"] / n if n else 0
    stats["avg_premium_pct_per_week"] = stats["premium"] / n if n else 0
    stats["premium_by_year_pct"] = {y: round(v * 100, 2) for y, v in sorted(prem_by_year.items())}
    return stats


def main():
    h = load()
    res = {}
    for name, kw in (("Full routine (45% + roll down + roll up&out)", {}),
                     ("45% only, no rolling", dict(roll_down=False, roll_up=False)),
                     ("45% + roll down only", dict(roll_up=False)),
                     ("45% + roll up&out only", dict(roll_down=False))):
        s = simulate(h, **kw)
        res[name] = s
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                     if k not in ("assigned_dates", "premium_by_year_pct")})
    full = res["Full routine (45% + roll down + roll up&out)"]
    print("assigned (full routine):", *full["assigned_dates"], sep="\n  ")
    print("premium by year (full):", full["premium_by_year_pct"])
    for since in ("2020-01-01", "2024-01-01"):
        s = simulate(h[h.index >= since])
        print(f"since {since[:4]}:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                                       if k not in ("assigned_dates", "premium_by_year_pct")})
        res[f"full since {since[:4]}"] = s
    (OUT / "cc2_summary.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
