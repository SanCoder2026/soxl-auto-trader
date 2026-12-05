"""Lab 19: trend-filter length (100 / 150 / 200-day) for the live 3-strategy blend.

Live blend (equal weight): vol_breakout (n=20, surge=1.2, hold=20, no trend filter, lag=1),
voltarget (trend filter SMA n, target vol 0.6, long only), overnight (SOX > SMA n, size 0.5).
Only n changes (100 / 150 / 200, plus 50 for reference); everything else is as live.
Two eras: 2010-2026 (real SOXL) and 2002-2026 (synthetic 3x before 2010; covers 2002 and 2008 bottoms).
Reports: return, max drawdown, Sharpe, time invested, trade win rate, and bottom-catching:
for every SOX bear market (peak-to-trough fall >= 30%), the days and SOX rise from the trough
until the blend is >= 25% invested, and SOXL's move from the trough to that entry.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
import lab  # noqa: E402
import lab2  # noqa: E402
import volume  # noqa: E402

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)


def market(start):
    df = lab.load()
    R = lab.build_returns(df)
    f = lab.feats(df)
    try:
        f = volume.add_feats({k: v.reindex(R.index) for k, v in f.items()}, volume.load_soxx(), R.index)
    except Exception as e:
        print("volume unavailable", e)
        f = {k: v.reindex(R.index) for k, v in f.items()}
        f["has_vol"] = pd.Series(False, index=R.index)
    R = R[R.index >= start]
    f = {k: v.reindex(R.index) for k, v in f.items()}
    return R, f


def blend(R, f, n):
    pb = volume.s_vol_breakout(f, n=20, surge=1.2, hold=20, trend=0, lag=1).reindex(R.index).fillna(0)
    pv = lab.s_voltarget(f, n=n, target=0.6, short=0.0).reindex(R.index).fillna(0)
    po = lab2.s_overnight(f, n=n, vmax=1.0, size=0.5).reindex(R.index).fillna(0)
    rb, rv, ro = lab.run(pb, R).fillna(0), lab.run(pv, R).fillna(0), lab2.run_overnight(po, R).fillna(0)
    r = (rb + rv + ro) / 3
    expo = (pb + pv + po) / 3  # share of the account exposed (overnight part counts while held)
    return r, expo, pv


def trade_stats(pos, R):
    """Round trips of the trend leg (entry when pos goes >0, exit when 0); win = SOXL return over the hold > 0."""
    on = (pos > 0).astype(int)
    starts = on.index[(on.diff() == 1)]
    ends = on.index[(on.diff() == -1)]
    wins = rets = 0
    rs = []
    for s in starts:
        e = ends[ends > s]
        e = e[0] if len(e) else on.index[-1]
        r = float((1 + R["r_bull"].loc[s:e]).prod() - 1)
        rs.append(r)
    rs = np.array(rs)
    return dict(trades=len(rs), win_rate=float((rs > 0).mean()) if len(rs) else np.nan,
                avg_win=float(rs[rs > 0].mean()) if (rs > 0).any() else np.nan,
                avg_loss=float(rs[rs <= 0].mean()) if (rs <= 0).any() else np.nan)


def bottoms(sox, thr=0.30):
    """Troughs of SOX bear markets (>= thr decline from running peak, trough = min before a new high)."""
    out, peak, pk_i, in_bear, tr_i = [], sox.iloc[0], sox.index[0], False, None
    for d, v in sox.items():
        if v > peak:
            if in_bear:
                out.append((pk_i, tr_i))
            peak, pk_i, in_bear, tr_i = v, d, False, None
        else:
            if v <= peak * (1 - thr):
                in_bear = True
            if in_bear and (tr_i is None or v < sox[tr_i]):
                tr_i = d
    if in_bear:
        out.append((pk_i, tr_i))
    return out


def catch(expo, f, R, troughs, level=0.25):
    rows = []
    sox = f["c"]
    soxl = (1 + R["r_bull"]).cumprod()
    for pk, tr in troughs:
        after = expo.loc[tr:]
        hit = after[after >= level]
        if not len(hit):
            rows.append(dict(trough=str(tr.date()), days=None)); continue
        d = hit.index[0]
        rows.append(dict(peak=str(pk.date()), trough=str(tr.date()), entry=str(d.date()),
                         trading_days=int(len(R.loc[tr:d]) - 1), sox_rise_missed=float(sox[d] / sox[tr] - 1),
                         soxl_rise_missed=float(soxl[d] / soxl[tr] - 1)))
    return rows


def main():
    res = {}
    for era, start in (("2010-2026 real SOXL", "2010-03-12"), ("2002-2026 incl. synthetic", "2002-01-01")):
        R, f = market(start)
        troughs = bottoms(f["c"].dropna())
        res[era] = {"bear_markets": [(str(a.date()), str(b.date())) for a, b in troughs]}
        bh = lab.stats(R["r_bull"].fillna(0))
        res[era]["buy_hold_soxl"] = {k: bh[k] for k in ("cagr", "maxdd", "sharpe")}
        for n in (50, 100, 150, 200):
            r, expo, pv = blend(R, f, n)
            s = lab.stats(r)
            half = r.index[len(r) // 2]
            row = {k: s[k] for k in ("cagr", "maxdd", "sharpe")}
            row["time_invested"] = float((expo > 0).mean())
            row["cagr_1st_half"] = lab.stats(r[r.index < half])["cagr"]
            row["cagr_2nd_half"] = lab.stats(r[r.index >= half])["cagr"]
            row["last_12m"] = float((1 + r.tail(252)).prod() - 1)
            row.update({f"trend_leg_{k}": v for k, v in trade_stats(pv, R).items()})
            c = catch(expo, f, R, troughs)
            row["bottoms"] = c
            ok = [x for x in c if x.get("trading_days") is not None]
            row["avg_days_after_bottom"] = float(np.mean([x["trading_days"] for x in ok])) if ok else None
            row["avg_sox_rise_missed"] = float(np.mean([x["sox_rise_missed"] for x in ok])) if ok else None
            res[era][f"SMA {n}"] = row
            print(era, n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "bottoms"})
        for n in (100, 150, 200):
            print("  bottoms", n, [(x["trough"], x.get("trading_days"), round(x.get("sox_rise_missed") or 0, 2))
                                   for x in res[era][f"SMA {n}"]["bottoms"]])
    (OUT / "lab19_summary.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
