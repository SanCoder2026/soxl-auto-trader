"""Lab 15: small long-dated SOXL call overlay on top of the unchanged live method (tournament + ladder C + 10-day re-entry).
Buy calls when a new stock cycle starts (daily leg 0 -> >0); sell them when the stock position fully exits (daily leg -> 0).
Pricing: Black-Scholes on SOXL, IV = 1.15 x realised 60d vol (floor 50%), 3% spread each way. Roll when < 63 trading days left.
Premium is financed (shares already use ~all cash) at T-bill + 3%."""
import sys
from math import erf, exp, log, sqrt
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, lab9, lab12, volume
from lab import FAMILIES, stats

SPREAD, IV_MULT, IV_FLOOR, ROLL_DAYS, MARGIN_SPREAD = 0.03, 1.15, 0.50, 63, 0.03


def ncdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def bs_call(S, K, T, r, v):
    if T <= 0:
        return max(S - K, 0.0)
    d1 = (log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrt(T)); d2 = d1 - v * sqrt(T)
    return S * ncdf(d1) - K * exp(-r * T) * ncdf(d2)


def overlay(r_base, daily, R, budget, mny, days):
    S = (1 + R["r_bull"]).cumprod().values
    vol = (R["r_bull"].rolling(60, min_periods=20).std() * np.sqrt(252)).bfill().values
    iv = np.maximum(vol * IV_MULT, IV_FLOOR)
    rf_d = R["rf"].values; D = np.clip(daily.values, 0, 1); rb = r_base.values
    n = len(S); E = 1.0; eq = np.ones(n)
    units = 0.0; K = 0.0; left = 0; val = 0.0; debt = 0.0; trades = []
    entry_cost = 0.0
    for t in range(1, n):
        E *= (1 + rb[t])
        if units > 0:
            left -= 1
            newval = units * bs_call(S[t], K, left / 252, rf_d[t] * 252, iv[t])
            E += newval - val; val = newval
            E -= debt * (rf_d[t] + MARGIN_SPREAD / 252)
            if left <= ROLL_DAYS and D[t] > 0:  # roll to a fresh long-dated call, same budget fraction of value
                proceeds = val * (1 - SPREAD); E -= val - proceeds
                K = S[t] * mny; left = days
                px = bs_call(S[t], K, days / 252, rf_d[t] * 252, iv[t]) * (1 + SPREAD)
                units = proceeds / px; val = units * px / (1 + SPREAD); E -= units * px - val
        if units > 0 and D[t] <= 0:  # stock exit -> sell calls together
            proceeds = val * (1 - SPREAD); E -= val - proceeds
            trades.append(proceeds / entry_cost - 1)
            debt = max(debt - proceeds, 0.0); units = 0.0; val = 0.0
        elif units == 0 and D[t] > 0 and D[t - 1] <= 0:  # new stock cycle -> buy calls
            K = S[t] * mny; left = days
            px = bs_call(S[t], K, days / 252, rf_d[t] * 252, iv[t]) * (1 + SPREAD)
            spend = budget * E; units = spend / px; val = spend / (1 + SPREAD)
            E -= spend - val; debt += spend; entry_cost = spend
        eq[t] = E
    tr = np.array(trades) if trades else np.array([0.0])
    return pd.Series(eq, index=R.index).pct_change().fillna(0), len(trades), float(np.mean(tr > 0)), float(np.median(tr))


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    L = ["# Lab 15 — small long-dated call overlay (stock method unchanged)", "",
         "Pricing model: Black-Scholes, IV = 1.15 x realised 60-day SOXL vol (min 50%), 3% spread each way, financing T-bill+3%.", ""]
    for name, R, years, ts in [("2004–2026", R0, list(range(2004, 2027)), "1995-01-01"),
                               ("2013–2026 real", R0[R0.index >= "2010-03-12"], list(range(2013, 2027)), "2010-03-12")]:
        f = {k: v.reindex(R.index) for k, v in f0.items()}
        fams = {**FAMILIES, **lab8.VB}
        cache = lab5.build(f, R, fams, overnight=name.endswith("real"))
        pos = {}
        for k in cache:
            fam, cfg = k.split("|", 1)
            fn = lab2.s_overnight if fam == "overnight" else fams[fam][0]
            prm = {a: (float(b) if "." in b else int(b)) for a, b in (kv.split("=") for kv in cfg.split(","))}
            pos[k] = fn(f, **prm).reindex(R.index).fillna(0)
        _, picks = lab2.wf_meta(cache, R, years, "topk_families", 3, train_start=ts)
        daily, on = lab8.portfolio_positions(pos, picks, R.index)
        base, _ = lab12.simulate(daily, on, R, lab9.bars_full(df, R), None, 0.0)
        m = R.index >= pd.Timestamp(f"{years[0]}-01-01")
        b = stats(base[m])
        L += [f"## {name} — current bot: CAGR {b['cagr']:+.1%}, MaxDD {b['maxdd']:.0%}, Sharpe {b['sharpe']:.2f}", "",
              "| Budget | Strike | Expiry | CAGR | MaxDD | Sharpe | call trades | % profitable | median call return |", "|---|---|---|---|---|---|---|---|---|"]
        for bud in (0.03, 0.05, 0.10):
            for mny, ml in ((0.8, "20% ITM"), (1.0, "ATM"), (1.2, "20% OTM")):
                for days, dl in ((126, "6 mo"), (252, "12 mo")):
                    r, nt, wr, med = overlay(base, daily, R, bud, mny, days)
                    s = stats(r[m])
                    flag = " ✅" if s["cagr"] > b["cagr"] and s["sharpe"] >= b["sharpe"] and s["maxdd"] >= b["maxdd"] - 0.02 else ""
                    L.append(f"| {bud:.0%} | {ml} | {dl} | {s['cagr']:+.1%}{flag} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {nt} | {wr:.0%} | {med:+.0%} |")
        L.append("")
    L.append("✅ = higher CAGR, Sharpe at least equal, drawdown no more than 2 points worse than the current bot.")
    text = "\n".join(L) + "\n"; print(text); (out / "lab15_summary.md").write_text(text)


if __name__ == "__main__":
    main()
