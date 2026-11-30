"""Lab 10: alternative profit ladders (user v2) x re-entry rules, walk-forward, live method.
A wide: +25/50/75/100/125/150% sell 5/10/15/20/25/10% of original; 15% remainder trails 10% from peak, floor +150%.
B fast: +15/20/30% sell 20/30/50%.   C partial: +20/30/50% sell 15/20/30%; 35% remainder trails, floor +60%.
Re-entry: signal (fresh strategy entry), recover (close back above avg sell price), cool10 (10 closes, strategy still long)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, lab9, volume
from lab import FAMILIES, stats

LADDERS = {
    "A wide": ([(0.25, .05), (0.50, .10), (0.75, .15), (1.00, .20), (1.25, .25), (1.50, .10)], 1.50),
    "B fast": ([(0.15, .20), (0.20, .30), (0.30, .50)], None),
    "C partial": ([(0.20, .15), (0.30, .20), (0.50, .30)], 0.60),
}


def simulate(daily, on, R, bars, up=None, rem_floor=None, reentry="signal", trail=0.10):
    O, H, Lo, C = bars
    D = np.clip(daily.values, 0, 1); Q = on.values
    rf = R["rf"].values; onb = R["on_bull"].fillna(0).values
    n = len(D); E = 1.0; P = 1.0; units = 0.0
    cost = 0.0; orig = 0.0; cap = 1.0; done = set(); sells = []; blocked = False; since = 0; peak = 0.0
    eq = np.ones(n); nsell = 0
    for t in range(1, n):
        Pp = P
        if units > 0 and up:
            o, h, l = Pp * O[t], Pp * H[t], Pp * Lo[t]
            for i, (g, fr) in enumerate(up):
                thr = cost * (1 + g)
                if i not in done and h >= thr and units > 0:
                    u = min(fr * orig, units); px = max(o, thr)
                    units -= u; E += u * (px - Pp) - u * px * lab.COST; sells.append((u, px)); nsell += 1
                    done.add(i); cap -= fr; blocked = True; since = 0
            peak = max(peak, h)
            if rem_floor is not None and len(done) == len(up) and units > 0 and peak >= cost * (1 + rem_floor):
                trig = max(cost * (1 + rem_floor), peak * (1 - trail))
                if l <= trig:
                    px = min(o, trig) * (1 - lab9.SLIP); u = units
                    units = 0.0; E += u * (px - Pp) - u * px * lab.COST; sells.append((u, px)); nsell += 1; cap = 0.0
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
            units = cost = orig = 0.0; cap = 1.0; done = set(); sells = []; blocked = False; peak = 0.0
            continue
        if blocked and sells:
            avg_sell = sum(u * p for u, p in sells) / sum(u for u, _ in sells)
            ok = (reentry == "recover" and P >= avg_sell) or (reentry == "cool10" and since >= 10)
            if ok:  # new ladder cycle on the combined position
                blocked = False; cap = 1.0; done = set(); sells = []; peak = 0.0; orig = 0.0
        eff = tgt * (max(cap, 0.0) if blocked else 1.0)
        want = eff * E / P
        if want > units + 1e-12:
            add = want - units
            cost = (cost * units + P * add) / (units + add) if units > 0 else P
            units = want; E -= add * P * lab.COST; orig = max(orig, units)
        elif want < units - 1e-12:
            E -= (units - want) * P * lab.COST; units = want
    return pd.Series(eq, index=R.index).pct_change().fillna(0), nsell


def era(name, R, f, df, years, train_start, L):
    fams = {**FAMILIES, **lab8.VB}
    cache = lab5.build(f, R, fams, overnight=name.startswith("2013"))
    pos = {}
    for k in cache:
        fam, cfg = k.split("|", 1)
        fn = lab2.s_overnight if fam == "overnight" else fams[fam][0]
        prm = {a: (float(b) if "." in b else int(b)) for a, b in (kv.split("=") for kv in cfg.split(","))}
        pos[k] = fn(f, **prm).reindex(R.index).fillna(0)
    _, picks = lab2.wf_meta(cache, R, years, "topk_families", 3, train_start=train_start)
    daily, on = lab8.portfolio_positions(pos, picks, R.index)
    bars = lab9.bars_full(df, R)
    m = R.index >= pd.Timestamp(f"{years[0]}-01-01")
    L += [f"## {name}", "", "| Ladder / re-entry | CAGR | MaxDD | Sharpe | 2020 | 2022 | 2024–26 | sells |", "|---|---|---|---|---|---|---|---|"]
    rows = [("baseline (no ladder)", None, None, "signal")]
    rows += [(f"{ln} / {ree}", lv, fl, ree) for ln, (lv, fl) in LADDERS.items() for ree in ("signal", "recover", "cool10")]
    for label, up, fl, ree in rows:
        r, ns = simulate(daily, on, R, bars, up, fl, ree)
        r = r[m]; s = stats(r)
        yr = lambda a, b: stats(r[(r.index >= a) & (r.index < b)])["cagr"]
        L.append(f"| {label} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {yr('2020-01-01','2021-01-01'):+.0%} | "
                 f"{yr('2022-01-01','2023-01-01'):+.0%} | {yr('2024-01-01','2027-01-01'):+.0%} | {ns} |")
    L.append("")


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    L = ["# Lab 10 — alternative profit ladders x re-entry rules (walk-forward, live method)", ""]
    era("2004–2026 (synthetic 3x before 2010)", R0, f0, df, list(range(2004, 2027)), "1995-01-01", L)
    R = R0[R0.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    era("2013–2026 real SOXL incl. overnight", R, f, df, list(range(2013, 2027)), "2010-03-12", L)
    text = "\n".join(L) + "\n"; print(text); (out / "lab10_summary.md").write_text(text)


if __name__ == "__main__":
    main()
