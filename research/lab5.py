"""Lab 5: do volume / money-flow / MACD strategies add anything? Walk-forward OOS, same rules as labs 2-4."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, volume
from lab import FAMILIES, grid, key, neighbors, run, stats


def build(f, R, fams, overnight=False):
    cache = {}
    for fam, (fn, params) in fams.items():
        for cfg in grid(params):
            cache[key(fam, cfg)] = {"fam": fam, "ret": run(fn(f, **cfg).reindex(R.index).fillna(0), R), "neighbors": neighbors(fam, cfg, params)}
    if overnight:
        for cfg in grid(lab2.OVERNIGHT):
            cache[key("overnight", cfg)] = {"fam": "overnight", "ret": lab2.run_overnight(lab2.s_overnight(f, **cfg), R).fillna(0),
                                            "neighbors": neighbors("overnight", cfg, lab2.OVERNIGHT)}
    return cache


def row(name, r):
    s = stats(r); s22 = stats(r[(r.index >= "2022-01-01") & (r.index < "2023-01-01")]); s08 = stats(r[(r.index >= "2007-10-01") & (r.index < "2009-04-01")])
    s24 = stats(r[r.index >= "2024-01-01"])
    return f"| {name} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {s08['cagr']:+.0%} | {s22['cagr']:+.0%} | {s24['cagr']:+.1%} |"


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    hdr = "| Strategy | CAGR | MaxDD | Sharpe | 2008 | 2022 | 2024–26 |\n|---|---|---|---|---|---|---|"
    L = ["# Lab 5 — volume / money-flow / MACD (walk-forward out-of-sample)", ""]

    # A) long history: 2004-2026, training anchored 1995 (volume families start mid-2001)
    vol_cache = build(f0, R0, volume.VOLUME_FAMILIES)
    base_cache = build(f0, R0, FAMILIES)
    yrs = list(range(2004, 2027))
    L += ["## A) 2004–2026 (synthetic 3x before 2010)", "", hdr]
    for fam in volume.VOLUME_FAMILIES:
        sub = {k: v for k, v in vol_cache.items() if v["fam"] == fam}
        L.append(row(f"family:{fam}", lab2.wf_meta(sub, R0, yrs, "best_single", train_start="1995-01-01")[0]))
    rb, _ = lab2.wf_meta(base_cache, R0, yrs, "topk_families", 3, train_start="1995-01-01")
    rv, pv = lab2.wf_meta({**base_cache, **vol_cache}, R0, yrs, "topk_families", 3, train_start="1995-01-01")
    L += [row("TOP-3 price families only (current)", rb), row("TOP-3 incl. volume families", rv),
          row("SOXL buy & hold", run(pd.Series(1.0, index=R0.index), R0)[lambda r: r.index >= "2004-01-01"])]
    L.append(f"\nLatest picks with volume families: {pv[-1]}")

    # B) real-SOXL era with overnight: 2013-2026, training anchored 2010
    R = R0[R0.index >= "2010-03-12"]; f = {k: v.reindex(R.index) for k, v in f0.items()}
    b2 = build(f, R, FAMILIES, overnight=True); v2 = build(f, R, volume.VOLUME_FAMILIES)
    yrs = list(range(2013, 2027))
    L += ["", "## B) 2013–2026 real SOXL, incl. overnight family", "", hdr]
    for fam in volume.VOLUME_FAMILIES:
        sub = {k: v for k, v in v2.items() if v["fam"] == fam}
        L.append(row(f"family:{fam}", lab2.wf_meta(sub, R, yrs, "best_single")[0]))
    for lg in (0, 1):
        sub = {k: v for k, v in v2.items() if v["fam"] == "vol_breakout" and k.endswith(f"lag={lg}")}
        L.append(row(f"vol_breakout lag={lg} only", lab2.wf_meta(sub, R, yrs, "best_single")[0]))
    rb, _ = lab2.wf_meta(b2, R, yrs, "topk_families", 3)
    rv, pv = lab2.wf_meta({**b2, **v2}, R, yrs, "topk_families", 3)
    L += [row("TOP-3 current library", rb), row("TOP-3 incl. volume families", rv)]
    L.append(f"\nLatest picks with volume families: {pv[-1]}")
    text = "\n".join(L) + "\n"
    print(text)
    (out / "lab5_summary.md").write_text(text)


if __name__ == "__main__":
    main()
