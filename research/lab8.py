"""Lab 8: intraday circuit breaker on the live method (top-3 families, yearly, walk-forward).
day_drop X: sell if the held ETF trades X% below yesterday's close.  peak_trail Y: sell if it trades Y%
below its best close since entry.  cooldown k: no re-entry for k closes.  Fill = min(open, trigger) - 1% (bot
checks every 15 min).  Stops only act on the daily-hold leg (overnight leg is sold at the open anyway)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, volume
from lab import FAMILIES, stats

VB = {"vol_breakout": (volume.s_vol_breakout, {**volume.VOLUME_FAMILIES["vol_breakout"][1], "lag": [1]})}
FILL_PENALTY = 0.01


def etf_bars(df, R):
    """Open/low/close of SOXL & SOXS: real where available, else synthetic from ^SOX (3x of index moves)."""
    out = {}
    pc = df["sox"].shift(1)
    for side, lev, real in ((1, 3, "soxl"), (-1, -3, "soxs")):
        o_syn = 1 + lev * (df["sox_o"] / pc - 1)
        worst = df["sox_l"] if lev > 0 else df["sox_h"]
        l_syn = 1 + lev * (worst / pc - 1)
        prev = df[real].shift(1)
        o_real, l_real = df[f"{real}_o"] / prev, df[f"{real}_l"] / prev
        o = o_real.where(o_real.notna(), o_syn).reindex(R.index)
        l = l_real.where(l_real.notna(), l_syn).reindex(R.index)
        out[side] = (o.clip(lower=0.01), np.minimum(l, o).clip(lower=0.01))  # as ratios to prior close
    return out


def portfolio_positions(cache_pos, picks, index):
    """Daily-leg and overnight-leg positions from the yearly picks (equal weight)."""
    daily = pd.Series(0.0, index=index); on = pd.Series(0.0, index=index)
    starts = [pd.Timestamp(p["year"]) for p in picks] + [index[-1] + pd.Timedelta(days=1)]
    for p, a, b in zip(picks, starts[:-1], starts[1:]):
        m = (index >= a) & (index < b)
        w = 1 / len(p["chosen"])
        for k in p["chosen"]:
            if k.startswith("overnight"):
                on[m] += w * cache_pos[k][m]
            else:
                daily[m] += w * cache_pos[k][m]
    return daily, on


def simulate(daily, on, R, bars, mode=None, x=0.0, cooldown=0):
    idx = R.index; n = len(idx)
    rb, rs, rf = R["r_bull"].values, R["r_bear"].values, R["rf"].values
    onb = R["on_bull"].fillna(0).values
    D, Q = daily.values, on.values
    O = {1: bars[1][0].values, -1: bars[-1][0].values}; Lw = {1: bars[1][1].values, -1: bars[-1][1].values}
    ret = np.zeros(n); held = 0.0; peak = 1.0; level = 1.0; cool = 0; stops = 0
    for t in range(1, n):
        p = D[t - 1] if cool == 0 else 0.0
        cool = max(cool - 1, 0)
        side = 1 if p > 0 else (-1 if p < 0 else 0)
        if side and np.sign(held) != side:
            peak = level = 1.0  # new position: reset peak tracking
        turn = abs(p - held)
        r_etf = rb[t] if side == 1 else (rs[t] if side == -1 else 0.0)
        leg = abs(p) * r_etf
        if side and mode:
            trig = (1 - x) if mode == "day_drop" else (peak * (1 - x) / level)  # as ratio to prior close
            o, lo = O[side][t], Lw[side][t]
            if np.isfinite(lo) and lo <= trig:
                fill = min(o, trig) * (1 - FILL_PENALTY)
                leg = abs(p) * (fill - 1)
                stops += 1; cool = cooldown; turn += abs(p)
                held = 0.0
                ret[t] = leg + (1 - abs(p)) * rf[t] + Q[t - 1] * (onb[t] - 0.001) - turn * lab.COST
                peak = level = 1.0
                continue
        held = p
        if side:
            level *= (1 + r_etf); peak = max(peak, level)
        ret[t] = leg + (1 - abs(p) - Q[t - 1]) * rf[t] + Q[t - 1] * (onb[t] - 0.001) - turn * lab.COST
    return pd.Series(ret, index=idx), stops


def era(name, R, f, df, fams, years, train_start, L):
    cache = lab5.build(f, R, fams, overnight=name.startswith("2013"))
    pos = {}
    for k, v in cache.items():
        fam, cfg = k.split("|", 1)
        fn = lab2.s_overnight if fam == "overnight" else {**FAMILIES, **VB}[fam][0]
        params = dict(kv.split("=") for kv in cfg.split(","))
        params = {a: (float(b) if "." in b else int(b)) for a, b in params.items()}
        pos[k] = fn(f, **params).reindex(R.index).fillna(0)
    _, picks = lab2.wf_meta(cache, R, years, "topk_families", 3, train_start=train_start)
    daily, on = portfolio_positions(pos, picks, R.index)
    bars = etf_bars(df, R)
    m = R.index >= pd.Timestamp(f"{years[0]}-01-01")
    L += [f"## {name}", "", "| Rule | CAGR | MaxDD | Sharpe | 2008 | 2020 | 2022 | stops |", "|---|---|---|---|---|---|---|---|"]
    rows = [("no circuit breaker", None, 0, 0)]
    rows += [(f"day_drop {int(x*100)}% cool {c}", "day_drop", x, c) for x in (0.07, 0.10, 0.12, 0.15, 0.20) for c in (0, 1, 3)]
    rows += [(f"peak_trail {int(x*100)}% cool {c}", "peak_trail", x, c) for x in (0.20, 0.25, 0.30, 0.40) for c in (1, 3)]
    res = {}
    for label, mode, x, c in rows:
        r, st = simulate(daily, on, R, bars, mode, x, c)
        r = r[m]
        s = stats(r)
        def yr(a, b):
            return stats(r[(r.index >= a) & (r.index < b)])["cagr"]
        L.append(f"| {label} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {yr('2008-01-01','2009-01-01'):+.0%} | "
                 f"{yr('2020-01-01','2021-01-01'):+.0%} | {yr('2022-01-01','2023-01-01'):+.0%} | {st} |")
        res[label] = s
    L.append("")
    return res


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    L = ["# Lab 8 — intraday circuit breaker (walk-forward, live method)", ""]
    era("2004–2026 (synthetic 3x before 2010)", R0, f0, df, {**FAMILIES, **VB}, list(range(2004, 2027)), "1995-01-01", L)
    R = R0[R0.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    era("2013–2026 real SOXL incl. overnight", R, f, df, {**FAMILIES, **VB}, list(range(2013, 2027)), "2010-03-12", L)
    text = "\n".join(L) + "\n"; print(text); (out / "lab8_summary.md").write_text(text)


if __name__ == "__main__":
    main()
