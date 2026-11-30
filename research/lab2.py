"""Lab 2: overnight strategies + meta-rules (how the bot should combine strategies), all on the
real-SOXL era (2010+) so every family has the same data. Test years 2013-2026, anchored training from 2010."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import lab  # noqa: E402
from lab import FAMILIES, TDAYS, grid, key, neighbors, objective, run, stats  # noqa: E402

ON_COST = 0.0010  # round trip per overnight hold (buy near close, sell at open)


def s_overnight(f, n, vmax, size):
    """Hold SOXL overnight only (buy ~close, sell next open): never a day trade.
    n=0: every night; else only when SOX > SMA(n). vmax: skip nights when vol percentile above it."""
    ok = pd.Series(True, index=f["c"].index)
    if n:
        ok &= f["c"] > f[f"sma{n}"]
    if vmax < 1:
        ok &= f["vol20_pct"] < vmax
    return ok.astype(float) * size


OVERNIGHT = {"n": [0, 50, 100, 200], "vmax": [0.7, 0.85, 1.0], "size": [0.5, 1.0]}


def run_overnight(pos, R):
    p = pos.shift(1).fillna(0)
    return (p * R["on_bull"].fillna(0) - p * ON_COST + (1 - p) * R["rf"]).where(R["on_bull"].notna(), np.nan)


def wf_meta(cache, R, years, rule, k=3, train_start="2010-03-12", freq="YS"):
    """Walk-forward test of a meta-rule that turns the library into one portfolio each year."""
    out, picks = [], []
    t0 = pd.Timestamp(train_start)
    fams = sorted({v["fam"] for v in cache.values()})
    starts = pd.date_range(f"{years[0]}-01-01", f"{years[-1] + 1}-01-01", freq=freq)
    for a, b in zip(starts[:-1], starts[1:]):
        Y = a.date().isoformat()

        def sc(key_):
            r = cache[key_]["ret"]
            s = objective(r[(r.index >= t0) & (r.index < a)])
            nb = [j for j in cache[key_]["neighbors"] if j in cache]
            if nb:
                s = 0.5 * s + 0.5 * np.mean([objective(cache[j]["ret"][(cache[j]["ret"].index >= t0) & (cache[j]["ret"].index < a)]) for j in nb])
            return s
        scores = {kk: sc(kk) for kk in cache}
        best_in_fam = {fm: max((kk for kk in cache if cache[kk]["fam"] == fm), key=scores.get) for fm in fams}
        if rule == "best_single":
            chosen = [max(scores, key=scores.get)]
        elif rule == "family_ensemble":
            chosen = list(best_in_fam.values())
        elif rule == "topk_families":
            chosen = sorted(best_in_fam.values(), key=scores.get, reverse=True)[:k]
        elif rule == "topk_positive":
            chosen = [x for x in sorted(best_in_fam.values(), key=scores.get, reverse=True)[:k] if scores[x] > 0.5] or \
                     [max(scores, key=scores.get)]
        else:
            raise ValueError(rule)
        r = pd.concat([cache[c]["ret"] for c in chosen], axis=1).mean(axis=1)
        out.append(r[(r.index >= a) & (r.index < b)])
        picks.append({"year": Y, "chosen": chosen})
    return pd.concat(out), picks


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load()
    R = lab.build_returns(df)
    f = {k: v.reindex(R.index) for k, v in lab.feats(df).items()}
    R = R[R.index >= "2010-03-12"]
    f = {k: v.reindex(R.index) for k, v in f.items()}

    cache = {}
    for fam, (fn, params) in FAMILIES.items():
        for cfg in grid(params):
            kk = key(fam, cfg)
            cache[kk] = {"fam": fam, "ret": run(fn(f, **cfg).reindex(R.index).fillna(0), R), "neighbors": neighbors(fam, cfg, params)}
    for cfg in grid(OVERNIGHT):
        kk = key("overnight", cfg)
        cache[kk] = {"fam": "overnight", "ret": run_overnight(s_overnight(f, **cfg), R).fillna(0),
                     "neighbors": neighbors("overnight", cfg, OVERNIGHT)}

    years = list(range(2013, 2027))
    res = {}
    for rule in ("best_single", "family_ensemble", "topk_families", "topk_positive"):
        for k in ((2, 3, 4) if rule.startswith("topk") else (0,)):
            r, picks = wf_meta(cache, R, years, rule, k)
            res[f"{rule}{k or ''}"] = {"stats": stats(r), "2022": stats(r[(r.index >= "2022-01-01") & (r.index < "2023-01-01")]),
                                       "2024-26": stats(r[r.index >= "2024-01-01"]), "last": picks[-2:],
                                       "_r": r}
    # per-family walk-forward (best config in family each year)
    for fam in sorted({v["fam"] for v in cache.values()}):
        sub = {k_: v for k_, v in cache.items() if v["fam"] == fam}
        r, picks = wf_meta(sub, R, years, "best_single")
        res[f"family:{fam}"] = {"stats": stats(r), "2022": stats(r[(r.index >= "2022-01-01") & (r.index < "2023-01-01")]),
                                "2024-26": stats(r[r.index >= "2024-01-01"]), "last": picks[-1:], "_r": r}
    bh = run(pd.Series(1.0, index=R.index), R)
    bh = bh[bh.index >= "2013-01-01"]
    sox = R["r_sox"][R.index >= "2013-01-01"]
    res["SOXL_buy_hold"] = {"stats": stats(bh), "2022": stats(bh[(bh.index >= "2022-01-01") & (bh.index < "2023-01-01")]),
                            "2024-26": stats(bh[bh.index >= "2024-01-01"])}
    res["SOX_index_1x"] = {"stats": stats(sox), "2022": stats(sox[(sox.index >= "2022-01-01") & (sox.index < "2023-01-01")]),
                           "2024-26": stats(sox[sox.index >= "2024-01-01"])}
    # correlation of overnight vs voltarget family returns (diversification value)
    try:
        res["corr_overnight_vs_voltarget"] = round(float(res["family:overnight"]["_r"].corr(res["family:voltarget"]["_r"])), 3)
    except Exception:
        pass

    lines = ["# Lab 2 — meta-rules & overnight (walk-forward OOS 2013–2026, training anchored at 2010)", "",
             "| Rule / family | CAGR | MaxDD | Sharpe | 2022 | 2024–26 CAGR |", "|---|---|---|---|---|---|"]
    for name, v in res.items():
        if not isinstance(v, dict):
            continue
        s, s22, s24 = v["stats"], v["2022"], v["2024-26"]
        line = f"| {name} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {s22['cagr']:+.0%} | {s24['cagr']:+.1%} |"
        lines.append(line); print(line)
    lines.append(f"\ncorr(overnight, voltarget) = {res.get('corr_overnight_vs_voltarget')}")
    for name, v in res.items():
        if isinstance(v, dict) and v.get("last"):
            lines.append(f"- {name} latest picks: {v['last']}")
    (out / "lab2_summary.md").write_text("\n".join(lines) + "\n")
    (out / "lab2.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "_r"} if isinstance(v, dict) else v
                                                for k, v in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
