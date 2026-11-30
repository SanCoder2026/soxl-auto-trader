"""Lab 4: how often should the bot re-select strategies? (top-3 families, 2010+ incl. overnight, OOS 2013-2026)"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2
from lab import FAMILIES, grid, key, neighbors, run, stats


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); R = lab.build_returns(df)
    f0 = lab.feats(df)
    R = R[R.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    cache = {}
    for fam, (fn, params) in FAMILIES.items():
        for cfg in grid(params):
            cache[key(fam, cfg)] = {"fam": fam, "ret": run(fn(f, **cfg).reindex(R.index).fillna(0), R), "neighbors": neighbors(fam, cfg, params)}
    for cfg in grid(lab2.OVERNIGHT):
        cache[key("overnight", cfg)] = {"fam": "overnight", "ret": lab2.run_overnight(lab2.s_overnight(f, **cfg), R).fillna(0),
                                        "neighbors": neighbors("overnight", cfg, lab2.OVERNIGHT)}
    rows = ["# Lab 4 — re-selection frequency (top-3 families, OOS 2013–2026)", "", "| Re-select | CAGR | MaxDD | Sharpe | 2022 | 2024–26 |", "|---|---|---|---|---|---|"]
    for freq, name in [("YS", "yearly"), ("QS", "quarterly"), ("MS", "monthly")]:
        r, picks = lab2.wf_meta(cache, R, list(range(2013, 2027)), "topk_families", 3, freq=freq)
        s = stats(r); s22 = stats(r[(r.index >= "2022-01-01") & (r.index < "2023-01-01")]); s24 = stats(r[r.index >= "2024-01-01"])
        changes = sum(1 for a, b in zip(picks[:-1], picks[1:]) if a["chosen"] != b["chosen"])
        line = f"| {name} ({changes} changes) | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {s22['cagr']:+.0%} | {s24['cagr']:+.1%} |"
        rows.append(line); print(line)
    (out / "lab4_summary.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
