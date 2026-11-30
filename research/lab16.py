"""Lab 16: scheduled events & overnight gaps (live method = tournament + ladder C + 10-day re-entry).
Diagnostics: SOXL overnight move on event gap-days vs normal days (2010+ real data).
Rules (regular-hours only):
  event rules: on the close BEFORE an event gap-day, skip the overnight leg and cut the daily position by `cut`,
               restoring it at the next OPEN or next CLOSE.
  gap rule:    if SOXL opens >= g below yesterday's close, sell everything at the open; strategies decide at the close."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import events, lab, lab2, lab5, lab8, lab9, lab10, volume
from lab import FAMILIES, stats

LAD, FLOOR = lab10.LADDERS["C partial"]
SLIP = 0.005


def simulate(daily, on, R, bars, ev=None, cut=0.0, restore="close", gap=None, cool=10, trail=0.10):
    O, H, Lo, C = bars
    D = np.clip(daily.values, 0, 1); Q = on.values.copy()
    rf = R["rf"].values; onb = R["on_bull"].fillna(0).values
    EV = ev.values if ev is not None else np.zeros(len(D), bool)
    n = len(D); E = 1.0; P = 1.0; units = 0.0
    cost = orig = 0.0; cap = 1.0; done = set(); blocked = False; since = 0; peak = 0.0
    pending_restore = 0.0; eq = np.ones(n); ngap = nev = 0
    for t in range(1, n):
        prev = P   # yesterday's close level
        Pp = prev  # reference price for marking held units (convention: all units marked from prev)
        o, h, l = prev * O[t], prev * H[t], prev * Lo[t]
        q_today = 0.0 if EV[t] else Q[t - 1]  # no overnight leg into an event gap-day
        # gap rule at the open
        if gap and units > 0 and O[t] <= 1 - gap:
            px = o * (1 - SLIP)
            E += units * (px - Pp) - units * px * lab.COST
            units = 0.0; cost = orig = 0.0; cap = 1.0; done = set(); blocked = False; peak = 0.0; ngap += 1
            pending_restore = 0.0
        # restore at the open after an event
        if pending_restore > 0 and restore == "open":
            add = pending_restore
            cost = (cost * units + o * add) / (units + add) if units > 0 else o
            E -= add * o * lab.COST
            E += add * (Pp - o)  # units are marked from prev; pre-adjust so the added units earn close - o
            units += add; orig = max(orig, units); pending_restore = 0.0
        if units > 0:
            def sell(u, px):
                nonlocal units, E
                u = min(u, units)
                units -= u; E += u * (px - Pp) - u * px * lab.COST
            for i, (g, fr) in enumerate(LAD):
                thr = cost * (1 + g)
                if units > 0 and i not in done and h >= thr:
                    sell(fr * orig, max(o, thr)); done.add(i); cap -= fr; blocked = True; since = 0
            peak = max(peak, h)
            if units > 0 and len(done) == len(LAD) and peak >= cost * (1 + FLOOR):
                trig = max(cost * (1 + FLOOR), peak * (1 - trail))
                if l <= trig:
                    sell(units, min(o, trig) * (1 - SLIP)); cap = 0.0
        P = prev * C[t]
        E += units * (P - Pp)
        cash = E - units * P
        E += max(cash - q_today * E, 0) * rf[t] + q_today * E * (onb[t] - 0.001)
        eq[t] = E
        since += 1
        tgt = D[t]
        if tgt <= 0:
            if units > 0:
                E -= units * P * lab.COST
            units = cost = orig = 0.0; cap = 1.0; done = set(); blocked = False; peak = 0.0; pending_restore = 0.0
            continue
        if blocked and since >= cool:
            blocked = False; cap = 1.0; done = set(); peak = 0.0; orig = 0.0
        eff = tgt * (max(cap, 0.0) if blocked else 1.0)
        want = eff * E / P
        nxt = t + 1 < n and EV[t + 1]
        if nxt and cut > 0:
            hold = want * (1 - cut); nev += 1
            pending_restore = (want - hold) if restore == "open" else 0.0
            want = hold
        if want > units + 1e-12:
            add = want - units
            cost = (cost * units + P * add) / (units + add) if units > 0 else P
            units = want; E -= add * P * lab.COST; orig = max(orig, units)
        elif want < units - 1e-12:
            E -= (units - want) * P * lab.COST; units = want
    return pd.Series(eq, index=R.index).pct_change().fillna(0), ngap, nev


def diag(R, evdf, L):
    on = R["on_bull"]; idr = R["id_bull"]
    real = on.notna()
    L += ["## SOXL overnight (close→open) move on event gap-days vs normal days, 2010–2026", "",
          "| Gap-day type | days | mean | median | % up | worst 5% | std |", "|---|---|---|---|---|---|---|"]
    def row(name, mask):
        x = on[mask & real]
        if not len(x):
            return
        L.append(f"| {name} | {len(x)} | {x.mean():+.2%} | {x.median():+.2%} | {(x > 0).mean():.0%} | {x.quantile(.05):+.1%} | {x.std():.1%} |")
    allev = pd.Series(False, index=R.index)
    for typ, names in [("chip earnings (all 12)", None), ("NVDA/AVGO/AMD/MU/TSM earnings", ["NVDA", "AVGO", "AMD", "MU", "TSM"]),
                       ("jobs report", "jobs"), ("FOMC day (open)", "fomc")]:
        if names == "jobs" or names == "fomc":
            d = evdf[evdf.type == names].gap_day
        else:
            sub = evdf[evdf.type == "earnings"]
            d = sub[sub.name.isin(names)].gap_day if names else sub.gap_day
        mask = R.index.isin(pd.DatetimeIndex(d))
        allev |= mask
        row(typ, pd.Series(mask, index=R.index))
    row("normal days (no event)", ~allev)
    x = idr[R.index.isin(pd.DatetimeIndex(evdf[evdf.type == "fomc"].gap_day)) & idr.notna()]
    if len(x):
        L.append(f"\nFOMC days intraday (open→close): mean {x.mean():+.2%}, std {x.std():.1%}, n={len(x)}")
    L.append("")


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    evdf = events.load_events(R0.index)
    evdf.to_csv(out / "events.csv", index=False)
    L = ["# Lab 16 — scheduled events & overnight gaps", "",
         f"Events found: " + ", ".join(f"{k} {v}" for k, v in evdf.type.value_counts().items()), ""]
    diag(R0[R0.index >= "2010-03-12"], evdf, L)
    sets = {"chip earnings": evdf[evdf.type == "earnings"].gap_day,
            "big-5 chip earnings": evdf[(evdf.type == "earnings") & evdf.name.isin(["NVDA", "AVGO", "AMD", "MU", "TSM"])].gap_day,
            "jobs report": evdf[evdf.type == "jobs"].gap_day,
            "all scheduled (earnings+jobs+FOMC)": evdf.gap_day}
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
        base_r, _, _ = simulate(daily, on, R, bars)
        b = stats(base_r[m])
        L += [f"## {name} — current bot: CAGR {b['cagr']:+.1%}, MaxDD {b['maxdd']:.0%}, Sharpe {b['sharpe']:.2f}", "",
              "| Rule | CAGR | MaxDD | Sharpe | 2020 | 2022 | events/gaps acted on |", "|---|---|---|---|---|---|---|"]
        def add(label, r, k):
            s = stats(r[m]); yr = lambda a, c: stats(r[m][(r[m].index >= a) & (r[m].index < c)])["cagr"]
            ok = " ✅" if s["cagr"] >= b["cagr"] and s["sharpe"] >= b["sharpe"] and s["maxdd"] >= b["maxdd"] else ""
            L.append(f"| {label} | {s['cagr']:+.1%}{ok} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {yr('2020-01-01','2021-01-01'):+.0%} | "
                     f"{yr('2022-01-01','2023-01-01'):+.0%} | {k} |")
        for en, days in sets.items():
            ev = pd.Series(R.index.isin(pd.DatetimeIndex(days)), index=R.index)
            r, _, k = simulate(daily, on, R, bars, ev, 0.0); add(f"{en}: skip overnight leg only", r, k)
            for cut in (0.5, 1.0):
                for rest in ("open", "close"):
                    r, _, k = simulate(daily, on, R, bars, ev, cut, rest)
                    add(f"{en}: cut {cut:.0%}, restore at {rest}", r, k)
        for g in (0.05, 0.08, 0.10, 0.15):
            r, ng, _ = simulate(daily, on, R, bars, gap=g); add(f"gap rule: sell at open if down ≥{g:.0%}", r, ng)
        L.append("")
    L.append("✅ = CAGR, Sharpe and drawdown all at least as good as the current bot.")
    text = "\n".join(L) + "\n"; print(text); (out / "lab16_summary.md").write_text(text)


if __name__ == "__main__":
    main()
