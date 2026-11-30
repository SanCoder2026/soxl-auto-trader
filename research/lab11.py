"""Lab 11: robustness of ladder C + cooldown re-entry (neighbours of the winning setting)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, lab9, lab10, volume
from lab import FAMILIES, stats


def sim_cool(daily, on, R, bars, up, floor, cool):
    # same as lab10.simulate with configurable cooldown
    lab10_reentry = f"cool{cool}"
    src = lab10.simulate
    return src(daily, on, R, bars, up, floor, "coolN" if False else lab10_reentry)


def patch():
    """Generalise lab10's cool10 to coolN."""
    import inspect, re
    code = inspect.getsource(lab10.simulate)
    code = code.replace('(reentry == "cool10" and since >= 10)', '(reentry.startswith("cool") and since >= int(reentry[4:]))')
    ns = {}
    exec(code, lab10.__dict__, ns)
    lab10.simulate = ns["simulate"]


def main(out_dir="research_out"):
    patch()
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = lab.load(); soxx = volume.load_soxx()
    R0 = lab.build_returns(df)
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, soxx, R0.index)
    L = ["# Lab 11 — robustness of ladder C + cooldown re-entry", ""]
    for name, R, f, years, ts in [("2004–2026", R0, f0, list(range(2004, 2027)), "1995-01-01"),
                                  ("2013–2026 real", R0[R0.index >= "2010-03-12"], None, list(range(2013, 2027)), "2010-03-12")]:
        if f is None:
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
        base = stats(lab10.simulate(daily, on, R, bars, None, None, "signal")[0][m])
        L += [f"## {name} — baseline CAGR {base['cagr']:+.1%}, Sharpe {base['sharpe']:.2f}, DD {base['maxdd']:.0%}", "",
              "| levels shift | cooldown | CAGR | Sharpe | MaxDD | better on all 3? |", "|---|---|---|---|---|---|"]
        wins = tot = 0
        for shift in (-0.05, 0.0, 0.05):
            lv = [(g + shift, fr) for g, fr in lab10.LADDERS["C partial"][0]]
            for cool in (5, 10, 15):
                s = stats(lab10.simulate(daily, on, R, bars, lv, 0.60 + shift, f"cool{cool}")[0][m])
                better = s["cagr"] >= base["cagr"] and s["sharpe"] >= base["sharpe"] and s["maxdd"] >= base["maxdd"]
                wins += better; tot += 1
                L.append(f"| {shift:+.0%} | {cool} | {s['cagr']:+.1%} | {s['sharpe']:.2f} | {s['maxdd']:.0%} | {'yes' if better else 'no'} |")
        L += [f"\n{wins}/{tot} neighbouring settings beat baseline on CAGR, Sharpe and drawdown.", ""]
    text = "\n".join(L) + "\n"; print(text); (out / "lab11_summary.md").write_text(text)


if __name__ == "__main__":
    main()
