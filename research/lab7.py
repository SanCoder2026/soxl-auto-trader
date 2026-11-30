"""Lab 7: prune the library to the 2-3 most robust configs per family and drop weak families.
Robust = good in BOTH halves of the pruning window (min of the two objectives).
Validation: prune on data before 2013 only, then walk-forward 2013-2026 (pruned vs full library).
Production list: re-prune on all data -> research_out/library.json (used by the live tournament)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, volume
from lab import FAMILIES, objective, stats

VB = {"vol_breakout": (volume.s_vol_breakout, {**volume.VOLUME_FAMILIES["vol_breakout"][1], "lag": [1]})}


def halves_score(r, a, b):
    r = r[(r.index >= a) & (r.index < b)]
    if len(r) < 500:
        return objective(r) if len(r) > 60 else np.nan
    mid = r.index[len(r) // 2]
    return min(objective(r[r.index < mid]), objective(r[r.index >= mid]))


def prune(cache, a, b, keep=3, top_families=5):
    fams = sorted({v["fam"] for v in cache.values()})
    kept, report = {}, {}
    for fm in fams:
        ks = [k for k in cache if cache[k]["fam"] == fm]
        sc = {k: halves_score(cache[k]["ret"], a, b) for k in ks}
        sc = {k: (s if np.isfinite(s) else -9) for k, s in sc.items()}
        top = sorted(ks, key=sc.get, reverse=True)[:keep]
        best = sc[top[0]]
        report[fm] = {"best_robust_score": round(best, 3), "kept": [(k, round(sc[k], 3)) for k in top], "of": len(ks)}
    ranked = sorted(report, key=lambda x: report[x]["best_robust_score"], reverse=True)
    keep_f = [fm for fm in ranked[:top_families] if report[fm]["best_robust_score"] > 0]
    for fm in report:
        report[fm]["dropped_family"] = fm not in keep_f
        if fm in keep_f:
            for k, _ in report[fm]["kept"]:
                kept[k] = cache[k]
    return kept, report


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    L = ["# Lab 7 — prune to the robust core", ""]
    hdr = "| Library | configs | CAGR | MaxDD | Sharpe | 2008 | 2022 | 2024–26 |\n|---|---|---|---|---|---|---|---|"

    def rowc(name, n, r):
        return lab5.row(name, r).replace(f"| {name} |", f"| {name} | {n} |")

    # ---- validation A: long era, prune on 1995-2003 only?  too short; use 1995-2012 window, test 2013-2026
    full_long = {**lab5.build(f0, R0, FAMILIES), **lab5.build(f0, R0, VB)}
    pr_long, rep_long = prune(full_long, pd.Timestamp("1995-01-01"), pd.Timestamp("2013-01-01"))
    yrs = list(range(2013, 2027))
    L += ["## Validation 1 — pruned on 1995–2012 data, tested 2013–2026 (synthetic before 2010)", "", hdr]
    for name, c in (("full library", full_long), ("pruned library", pr_long)):
        r, p = lab2.wf_meta(c, R0, yrs, "topk_families", 3, train_start="1995-01-01")
        L.append(rowc(name, len(c), r)); L.append(f"  - 2026 picks: {p[-1]['chosen']}")
    # ---- validation B: real era incl. overnight, prune on 2010-2015, test 2016-2026
    R = R0[R0.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    full_real = {**lab5.build(f, R, FAMILIES, True), **lab5.build(f, R, VB)}
    pr_real, rep_real = prune(full_real, pd.Timestamp("2010-03-12"), pd.Timestamp("2016-01-01"))
    yrs = list(range(2016, 2027))
    L += ["", "## Validation 2 — real SOXL era: pruned on 2010–2015, tested 2016–2026", "", hdr]
    for name, c in (("full library", full_real), ("pruned library", pr_real)):
        r, p = lab2.wf_meta(c, R, yrs, "topk_families", 3)
        L.append(rowc(name, len(c), r)); L.append(f"  - 2026 picks: {p[-1]['chosen']}")

    # ---- production: prune on ALL real-era data (2010-now), with overnight
    prod, rep_prod = prune(full_real, pd.Timestamp("2010-03-12"), pd.Timestamp("2030-01-01"))
    L += ["", "## Production library (pruned on 2010–now, both halves must be good)", ""]
    for fm, v in sorted(rep_prod.items(), key=lambda x: -x[1]["best_robust_score"]):
        status = "DROPPED" if v["dropped_family"] else "kept"
        L.append(f"- **{fm}** ({status}, best robust score {v['best_robust_score']}, kept {len(v['kept']) if not v['dropped_family'] else 0} of {v['of']}): "
                 + ", ".join(f"`{k.split('|', 1)[1]}` ({s})" for k, s in v["kept"]))
    (out / "library.json").write_text(json.dumps({"generated_on": str(pd.Timestamp.now().date()), "configs": sorted(prod),
                                                  "report": rep_prod}, indent=1))
    text = "\n".join(L) + "\n"; print(text); (out / "lab7_summary.md").write_text(text)


if __name__ == "__main__":
    main()
