"""Lab 6: which library should the live tournament use? Top-3 meta-rule, walk-forward, both eras.
Live-safe variants only: vol_breakout with lag=1 (decision at 15:45 can't see today's full volume)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, volume
from lab import FAMILIES


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    vb = {"vol_breakout": (volume.s_vol_breakout, {**volume.VOLUME_FAMILIES["vol_breakout"][1], "lag": [1]})}
    hdr = "| Library | CAGR | MaxDD | Sharpe | 2008 | 2022 | 2024–26 |\n|---|---|---|---|---|---|---|"
    L = ["# Lab 6 — which strategy library for the live tournament (top-3, yearly, walk-forward)", ""]
    base, vbc, allv = lab5.build(f0, R0, FAMILIES), lab5.build(f0, R0, vb), lab5.build(f0, R0, volume.VOLUME_FAMILIES)
    yrs = list(range(2004, 2027))
    L += ["## 2004–2026", "", hdr]
    for name, c in [("price only", base), ("price + vol_breakout(lag1)", {**base, **vbc}), ("price + all volume", {**base, **allv})]:
        r, p = lab2.wf_meta(c, R0, yrs, "topk_families", 3, train_start="1995-01-01")
        L.append(lab5.row(name, r)); L.append(f"  - 2026 picks: {p[-1]['chosen']}")
    R = R0[R0.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    base, vbc, allv = lab5.build(f, R, FAMILIES, True), lab5.build(f, R, vb), lab5.build(f, R, volume.VOLUME_FAMILIES)
    yrs = list(range(2013, 2027))
    L += ["", "## 2013–2026 (real SOXL, incl. overnight)", "", hdr]
    for name, c in [("price only", base), ("price + vol_breakout(lag1)", {**base, **vbc}), ("price + all volume", {**base, **allv})]:
        r, p = lab2.wf_meta(c, R, yrs, "topk_families", 3)
        L.append(lab5.row(name, r)); L.append(f"  - 2026 picks: {p[-1]['chosen']}")
    text = "\n".join(L) + "\n"; print(text); (out / "lab6_summary.md").write_text(text)


if __name__ == "__main__":
    main()
