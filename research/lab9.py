"""Lab 9: profit-taking / loss ladders + re-entry rule (user's design) on the live method, walk-forward.
Upside ladder (fractions of ORIGINAL position, vs average cost): +15% 5%, +20% 10%, +25% 15%, +30% 20%,
+35% 25%, +50% 10%; remainder (15%) exits once gain has exceeded +60% on a 10% pullback from peak, never below +60%.
Loss ladders: D1 -15/-25/-35% (1/3 each), D2 -10/-20/-30% (25/25/50%).
Re-entry after ladder sells: 'user' = when a close is >=15% below the cycle's average sell price (and strategies long);
'signal' = only after strategies fully exit and re-enter. Applies to the daily-hold leg; overnight leg unchanged."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, volume
from lab import FAMILIES, stats

UP = [(0.15, 0.05), (0.20, 0.10), (0.25, 0.15), (0.30, 0.20), (0.35, 0.25), (0.50, 0.10)]
DOWN = {"D1": [(-0.15, 1 / 3), (-0.25, 1 / 3), (-0.35, 1 / 3)], "D2": [(-0.10, 0.25), (-0.20, 0.25), (-0.30, 0.50)]}
SLIP = 0.005


def bars_full(df, R):
    pc = df["sox"].shift(1)
    o_s = 1 + 3 * (df["sox_o"] / pc - 1); h_s = 1 + 3 * (df["sox_h"] / pc - 1); l_s = 1 + 3 * (df["sox_l"] / pc - 1)
    prev = df["soxl"].shift(1)
    def pick(real, syn):
        r = df[real] / prev
        return r.where(r.notna(), syn).reindex(R.index)
    o, h, l = pick("soxl_o", o_s), pick("soxl_h", h_s), pick("soxl_l", l_s)
    c = (1 + R["r_bull"])
    h = np.maximum(h, np.maximum(o, c)); l = np.minimum(l, np.minimum(o, c))
    return o.values, h.values, l.values, c.values


def simulate(daily, on, R, bars, up=None, down=None, reentry="user"):
    """Long side only (all live picks are SOXL-or-cash; SOXS days are treated as cash here)."""
    O, H, Lo, C = bars
    D = np.clip(daily.values, 0, 1); Q = on.values
    rf = R["rf"].values; onb = R["on_bull"].fillna(0).values
    n = len(D); E = 1.0; P = 1.0; units = 0.0
    cost = 0.0; orig = 0.0; cap = 1.0; done_up, done_dn = set(), set()
    sells = []; block = None; peak = 0.0; rem_armed = False
    eq = np.ones(n); nsell = 0
    for t in range(1, n):
        # ---- during day t (holding set at close t-1) ----
        Pp = P
        if units > 0 and (up or down):
            o, h, l = Pp * O[t], Pp * H[t], Pp * Lo[t]
            def sell(u, px):
                nonlocal units, E, nsell
                u = min(u, units)
                if u <= 1e-12:
                    return
                units -= u; sells.append((u, px)); nsell += 1
                E += u * (px - Pp) - u * px * lab.COST  # realise vs prior-close mark
            if down:
                for i, (g, fr) in enumerate(down):
                    thr = cost * (1 + g)
                    if i not in done_dn and l <= thr:
                        sell(fr * orig, min(o, thr) * (1 - SLIP)); done_dn.add(i); cap -= fr
            if up:
                for i, (g, fr) in enumerate(up):
                    thr = cost * (1 + g)
                    if i not in done_up and h >= thr and units > 0:
                        sell(fr * orig, max(o, thr)); done_up.add(i); cap -= fr
                peak = max(peak, h)
                if peak >= cost * 1.60:
                    rem_armed = True
                if rem_armed and units > 0 and len(done_up) == len(up):
                    trig = max(cost * 1.60, peak * 0.90)
                    if l <= trig:
                        sell(units, min(o, trig) * (1 - SLIP)); cap = 0.0
            cap = max(cap, 0.0)
            if sells:
                avg_sell = sum(u * p for u, p in sells) / sum(u for u, _ in sells)
                block = 0.85 * avg_sell if reentry == "user" else np.inf
        # mark to close t
        P = Pp * C[t]
        E += units * (P - Pp)
        cash = E - units * P
        E += max(cash - Q[t - 1] * E, 0) * rf[t] + Q[t - 1] * E * (onb[t] - 0.001)
        eq[t] = E
        # ---- decision at close t for day t+1 ----
        tgt = D[t]
        if tgt <= 0:  # strategy exit: full reset
            if units > 0:
                E -= units * P * lab.COST
            units = 0.0; cost = 0.0; orig = 0.0; cap = 1.0; done_up, done_dn = set(), set(); sells = []; block = None
            peak = 0.0; rem_armed = False
            continue
        if block is not None and P <= block:  # re-entry condition met: new ladder cycle
            cap = 1.0; block = None; done_up, done_dn = set(), set(); sells = []; peak = 0.0; rem_armed = False
            orig = units  # re-based below
        eff = tgt * (cap if block is not None or cap < 1 else 1.0)
        want = eff * E / P
        if want > units + 1e-12:
            add = want - units
            cost = (cost * units + P * add) / (units + add) if units > 0 else P
            units = want; E -= add * P * lab.COST
            orig = max(orig, units)
        elif want < units - 1e-12:
            E -= (units - want) * P * lab.COST
            units = want
    return pd.Series(eq, index=R.index).pct_change().fillna(0), nsell


def era(name, R, f, df, fams, years, train_start, L):
    cache = lab5.build(f, R, fams, overnight=name.startswith("2013"))
    pos = {}
    for k in cache:
        fam, cfg = k.split("|", 1)
        fn = lab2.s_overnight if fam == "overnight" else {**FAMILIES, **lab8.VB}[fam][0]
        prm = {a: (float(b) if "." in b else int(b)) for a, b in (kv.split("=") for kv in cfg.split(","))}
        pos[k] = fn(f, **prm).reindex(R.index).fillna(0)
    _, picks = lab2.wf_meta(cache, R, years, "topk_families", 3, train_start=train_start)
    daily, on = lab8.portfolio_positions(pos, picks, R.index)
    bars = bars_full(df, R)
    m = R.index >= pd.Timestamp(f"{years[0]}-01-01")
    L += [f"## {name}", "", "| Rule | CAGR | MaxDD | Sharpe | 2020 | 2022 | 2024–26 | ladder sells |", "|---|---|---|---|---|---|---|---|"]
    variants = [("baseline (no ladders)", None, None, "user")]
    for ree in ("user", "signal"):
        variants += [(f"upside ladder, re-entry={ree}", UP, None, ree)]
        for dk, dv in DOWN.items():
            variants += [(f"loss ladder {dk}, re-entry={ree}", None, dv, ree), (f"upside + loss {dk}, re-entry={ree}", UP, dv, ree)]
    for label, up, dn, ree in variants:
        r, ns = simulate(daily, on, R, bars, up, dn, ree)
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
    L = ["# Lab 9 — profit-taking & loss ladders + re-entry (walk-forward, live method)", ""]
    era("2004–2026 (synthetic 3x before 2010)", R0, f0, df, {**FAMILIES, **lab8.VB}, list(range(2004, 2027)), "1995-01-01", L)
    R = R0[R0.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    era("2013–2026 real SOXL incl. overnight", R, f, df, {**FAMILIES, **lab8.VB}, list(range(2013, 2027)), "2010-03-12", L)
    text = "\n".join(L) + "\n"; print(text); (out / "lab9_summary.md").write_text(text)


if __name__ == "__main__":
    main()
