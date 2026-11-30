"""Lab 3: meta-rules across 2000-2026 (synthetic 3x before 2010) — do they survive the 2000-02 and 2008 crashes?"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2
from lab import FAMILIES, grid, key, neighbors, run, stats


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); R = lab.build_returns(df)
    f = {k: v.reindex(R.index) for k, v in lab.feats(df).items()}
    cache = {}
    for fam, (fn, params) in FAMILIES.items():
        for cfg in grid(params):
            cache[key(fam, cfg)] = {"fam": fam, "ret": run(fn(f, **cfg).reindex(R.index).fillna(0), R), "neighbors": neighbors(fam, cfg, params)}
    years = list(range(2000, 2027))
    rows = ["# Lab 3 — meta-rules 2000–2026 (anchored training from 1995)", "",
            "| Rule | 2000-26 CAGR | MaxDD | Sharpe | 2000-02 | 2008 | 2022 | 2010-26 CAGR |", "|---|---|---|---|---|---|---|---|"]
    def cut(r, a, b=None): return r[(r.index >= a) & ((r.index < b) if b else True)]
    res = {}
    for rule, k in [("best_single", 0), ("family_ensemble", 0), ("topk_families", 2), ("topk_families", 3), ("topk_families", 4), ("topk_positive", 3)]:
        r, picks = lab2.wf_meta(cache, R, years, rule, k, train_start="1995-01-01")
        res[f"{rule}{k or ''}"] = r
    for fam in FAMILIES:
        sub = {kk: v for kk, v in cache.items() if v["fam"] == fam}
        res[f"family:{fam}"] = lab2.wf_meta(sub, R, years, "best_single", train_start="1995-01-01")[0]
    res["SOXL_buy_hold"] = cut(run(pd.Series(1.0, index=R.index), R), "2000-01-01")
    res["SOX_index_1x"] = cut(R["r_sox"], "2000-01-01")
    for name, r in res.items():
        s, a, b, c, d = stats(r), stats(cut(r, "2000-01-01", "2003-01-01")), stats(cut(r, "2007-10-01", "2009-04-01")), \
            stats(cut(r, "2022-01-01", "2023-01-01")), stats(cut(r, "2010-04-01"))
        line = f"| {name} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {a['cagr']:+.0%}/yr | {b['cagr']:+.0%}/yr | {c['cagr']:+.0%} | {d['cagr']:+.1%} |"
        rows.append(line); print(line)
    (out / "lab3_summary.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
