"""Lab 18: can IC-weighted indicators (the nightly signal tracker's composite) trade SOXL better than the live method?

Walk-forward, no peeking: for each test year Y (2014+), indicator weights come only from data before Y
(same rule as trader/signal_tracker: weight = mean IC when significant over all prior history AND the prior year
with the same sign). The daily composite = weighted z-scores (z over the trailing 250 days).
Positions tested: long SOXL when composite > thr, SOXS when < -thr (and a long-only variant), thr grid.
Compared with buy & hold SOXL and the live tournament method (2013-26 OOS: about +22%/yr, max DD -59%).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
import lab  # noqa: E402
from trader.signal_tracker import indicators  # noqa: E402
from trader.tournament import load_market  # noqa: E402

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)


def weights_before(X, y, end):
    Xa, ya = X[X.index < end], y[y.index < end]
    w = {}
    for c in X:
        d = pd.concat([Xa[c], ya], axis=1).dropna()
        if len(d) < 500:
            continue
        ic_all = d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())
        d1 = d.tail(250)
        ic_1y = d1.iloc[:, 0].rank().corr(d1.iloc[:, 1].rank())
        t_all, t_1y = ic_all * np.sqrt(len(d)), ic_1y * np.sqrt(len(d1))
        if abs(t_all) > 2 and abs(t_1y) > 1.5 and np.sign(ic_all) == np.sign(ic_1y):
            w[c] = (ic_all + ic_1y) / 2
    return w


def main():
    df, R, f = load_market()
    X = indicators(df, R, f).drop(columns=["News score (Claude)"], errors="ignore")
    y = R["r_bull"].shift(-1)
    Z = (X - X.rolling(250).mean()) / X.rolling(250).std()
    comp = pd.Series(np.nan, index=X.index)
    log = {}
    for Y in range(2014, R.index[-1].year + 1):
        w = weights_before(X, y, pd.Timestamp(f"{Y}-01-01"))
        log[Y] = {k: round(v, 4) for k, v in w.items()}
        m = R.index.year == Y
        if w:
            ws = pd.Series(w)
            comp[m] = (Z.loc[m, ws.index].fillna(0) * ws).sum(axis=1) / ws.abs().sum()
        else:
            comp[m] = 0.0
    comp = comp[comp.index.year >= 2014]
    Rt = R.loc[comp.index]
    res = {"buy_hold_soxl": lab.stats(Rt["r_bull"])}
    for thr in (0.0, 0.25, 0.5, 0.75, 1.0):
        ls = pd.Series(np.where(comp > thr, 1.0, np.where(comp < -thr, -1.0, 0.0)), index=comp.index)
        lo = pd.Series(np.where(comp > thr, 1.0, 0.0), index=comp.index)
        res[f"long/short thr={thr}"] = lab.stats(lab.run(ls, Rt))
        res[f"long-only thr={thr}"] = lab.stats(lab.run(lo, Rt))
    # by half, for robustness
    half = comp.index[len(comp) // 2]
    for name in list(res):
        if name == "buy_hold_soxl":
            continue
        thr = float(name.split("=")[1]); ls = "long/short" in name
        pos = pd.Series(np.where(comp > thr, 1.0, np.where((comp < -thr) & ls, -1.0, 0.0)), index=comp.index)
        r = lab.run(pos, Rt)
        res[name]["cagr_1st_half"] = lab.stats(r[r.index < half])["cagr"]
        res[name]["cagr_2nd_half"] = lab.stats(r[r.index >= half])["cagr"]
    T = pd.DataFrame(res).T
    pd.set_option("display.width", 200)
    print(T.round(3).to_string())
    print("weights by year:", json.dumps(log, indent=0)[:3000])
    (OUT / "lab18_summary.json").write_text(json.dumps({"results": res, "weights_by_year": log,
                                                        "live_method_ref": {"cagr": 0.224, "maxdd": -0.59}},
                                                       indent=1, default=float))


if __name__ == "__main__":
    main()
    from trader.signal_tracker import run as track
    track()  # also seed state/signal_ic.json + reports/signal_tracker.md
