"""Lab 12: protect the REMAINDER after the profit ladder has started selling (ladder C + 10-day re-entry = current live).
Modes (active only after >=1 ladder sale): breakeven b (sell rest if price <= cost*(1+b)), trail x (sell rest if price
falls x from peak since first sale), ratchet (floor = previous ladder level: after +30% sale floor +20%, after +50% floor +30%)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, lab9, lab10, volume
from lab import FAMILIES, stats

LAD, FLOOR = lab10.LADDERS["C partial"]


def simulate(daily, on, R, bars, protect=None, pval=0.0, cool=10, trail=0.10):
    O, H, Lo, C = bars
    D = np.clip(daily.values, 0, 1); Q = on.values
    rf = R["rf"].values; onb = R["on_bull"].fillna(0).values
    n = len(D); E = 1.0; P = 1.0; units = 0.0
    cost = orig = 0.0; cap = 1.0; done = set(); sells = []; blocked = False; since = 0; peak = 0.0; peak_after = 0.0
    eq = np.ones(n); prot = 0
    for t in range(1, n):
        Pp = P
        if units > 0:
            o, h, l = Pp * O[t], Pp * H[t], Pp * Lo[t]

            def sell(u, px):
                nonlocal units, E
                u = min(u, units)
                units -= u; E += u * (px - Pp) - u * px * lab.COST; sells.append((u, px))
            # protection of the remainder (checked first: conservative ordering on the same day)
            if protect and done:
                if protect == "breakeven":
                    floor = cost * (1 + pval)
                elif protect == "trail":
                    floor = peak_after * (1 - pval)
                elif protect == "ratchet_last":  # user's version: floor = price of the most recent ladder sale - cushion
                    floor = cost * (1 + LAD[max(done)][0] - pval)
                else:  # ratchet: floor = previous level
                    lv = sorted(done)
                    floor = cost * (1 + (LAD[lv[-2]][0] if len(lv) >= 2 else pval))
                if l <= floor:
                    sell(units, min(o, floor) * (1 - lab9.SLIP)); cap = 0.0; blocked = True; since = 0; prot += 1
            for i, (g, fr) in enumerate(LAD):
                thr = cost * (1 + g)
                if units > 0 and i not in done and h >= thr:
                    sell(fr * orig, max(o, thr)); done.add(i); cap -= fr; blocked = True; since = 0
            peak = max(peak, h)
            if done:
                peak_after = max(peak_after, h)
            if units > 0 and len(done) == len(LAD) and peak >= cost * (1 + FLOOR):
                trig = max(cost * (1 + FLOOR), peak * (1 - trail))
                if l <= trig:
                    sell(units, min(o, trig) * (1 - lab9.SLIP)); cap = 0.0
        P = Pp * C[t]
        E += units * (P - Pp)
        cash = E - units * P
        E += max(cash - Q[t - 1] * E, 0) * rf[t] + Q[t - 1] * E * (onb[t] - 0.001)
        eq[t] = E
        since += 1
        tgt = D[t]
        if tgt <= 0:
            if units > 0:
                E -= units * P * lab.COST
            units = cost = orig = 0.0; cap = 1.0; done = set(); sells = []; blocked = False; peak = peak_after = 0.0
            continue
        if blocked and since >= cool:
            blocked = False; cap = 1.0; done = set(); sells = []; peak = peak_after = 0.0; orig = 0.0
        eff = tgt * (max(cap, 0.0) if blocked else 1.0)
        want = eff * E / P
        if want > units + 1e-12:
            add = want - units
            cost = (cost * units + P * add) / (units + add) if units > 0 else P
            units = want; E -= add * P * lab.COST; orig = max(orig, units)
        elif want < units - 1e-12:
            E -= (units - want) * P * lab.COST; units = want
    return pd.Series(eq, index=R.index).pct_change().fillna(0), prot


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    L = ["# Lab 12 — protecting the remainder after ladder sales (vs live: ladder C + 10-day re-entry)", ""]
    rows = [("live: ladder C, no remainder protection", None, 0.0)]
    rows += [(f"breakeven +{int(b*100)}%", "breakeven", b) for b in (0.0, 0.05, 0.10)]
    rows += [(f"trail {int(x*100)}% from peak", "trail", x) for x in (0.10, 0.15, 0.20)]
    rows += [("ratchet (floor = previous level; first floor = cost)", "ratchet", 0.0), ("ratchet (first floor = cost+5%)", "ratchet", 0.05)]
    rows += [(f"ratchet at last sale price, cushion {int(c*100)}%", "ratchet_last", c) for c in (0.0, 0.05, 0.10)]
    if len(sys.argv) > 1 and sys.argv[1] == "ratchet_only":
        rows = [rows[0]] + [r for r in rows if r[1] in ("ratchet", "ratchet_last")]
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
        bars = lab9.bars_full(df, R)
        m = R.index >= pd.Timestamp(f"{years[0]}-01-01")
        L += [f"## {name}", "", "| Remainder protection | CAGR | MaxDD | Sharpe | 2020 | 2022 | 2024–26 | triggers |", "|---|---|---|---|---|---|---|---|"]
        for label, mode, v in rows:
            r, pr = simulate(daily, on, R, bars, mode, v)
            r = r[m]; s = stats(r)
            yr = lambda a, b: stats(r[(r.index >= a) & (r.index < b)])["cagr"]
            L.append(f"| {label} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {yr('2020-01-01','2021-01-01'):+.0%} | "
                     f"{yr('2022-01-01','2023-01-01'):+.0%} | {yr('2024-01-01','2027-01-01'):+.0%} | {pr} |")
        L.append("")
    text = "\n".join(L) + "\n"; print(text)
    (out / ("lab13_ratchet_summary.md" if len(sys.argv) > 1 else "lab12_summary.md")).write_text(text)


if __name__ == "__main__":
    main()
