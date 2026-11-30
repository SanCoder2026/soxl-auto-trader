"""Lab 14: is SOXL the best vehicle? Same live method (tournament top-3 yearly + ladder C + 10-day re-entry) on other
3x ETFs, walk-forward. Each asset: its index drives signals + synthetic 3x before ETF inception; volume from its 1x ETF."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab, lab2, lab5, lab8, lab9, lab12, volume
from lab import FAMILIES, stats

ASSETS = {  # name: (signal index, bull 3x, bear 3x, volume ETF)
    "SOXL (semis)": ("^SOX", "SOXL", "SOXS", "SOXX"),
    "TQQQ (Nasdaq-100)": ("^NDX", "TQQQ", "SQQQ", "QQQ"),
    "UPRO (S&P 500)": ("^GSPC", "UPRO", "SPXU", "SPY"),
    "TECL (tech)": ("XLK", "TECL", "TECS", "XLK"),
    "TNA (small caps)": ("^RUT", "TNA", "TZA", "IWM"),
    "FAS (financials)": ("XLF", "FAS", "FAZ", "XLF"),
}


def yh(t):
    import yfinance as yf
    d = yf.Ticker(t).history(period="max", interval="1d", auto_adjust=True, actions=False)
    d.index = pd.to_datetime(d.index.date)
    return d


def make_loader(idx, bull, bear):
    def load(synth_path=None, fetch=True):
        ix, vix, irx, b, s = yh(idx), yh("^VIX"), yh("^IRX"), yh(bull), yh(bear)
        df = pd.DataFrame({"sox": ix["Close"], "sox_o": ix["Open"], "sox_h": ix["High"], "sox_l": ix["Low"],
                           "vix": vix["Close"], "irx": irx["Close"]}).dropna(subset=["sox"])
        df = df[df.index >= "1990-01-01"]
        df["vix"] = df["vix"].ffill(); df["rf"] = df["irx"].ffill().fillna(2.0) / 100 / lab.TDAYS
        df = df.join(b[["Open", "High", "Low", "Close"]].rename(columns={"Open": "soxl_o", "High": "soxl_h", "Low": "soxl_l", "Close": "soxl"}))
        df = df.join(s[["Open", "High", "Low", "Close"]].rename(columns={"Open": "soxs_o", "High": "soxs_h", "Low": "soxs_l", "Close": "soxs"}))
        return df
    return load


def run_asset(name, idx, bull, bear, vol_etf, L, summary):
    df = make_loader(idx, bull, bear)()
    R0 = lab.build_returns(df)
    vdf = yh(vol_etf).rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    f0 = volume.add_feats({k: v.reindex(R0.index) for k, v in lab.feats(df).items()}, vdf, R0.index)
    inception = df["soxl"].first_valid_index()
    both = R0[["r_bull_syn", "r_bull_real"]].dropna()
    corr = both.r_bull_syn.corr(both.r_bull_real) if len(both) > 250 else float("nan")
    L += [f"## {name} — signals {idx}, ETF since {inception.date()}, synthetic-vs-real corr {corr:.3f}", "",
          "| Period | Method CAGR | MaxDD | Sharpe | Buy&hold 3x CAGR | B&H MaxDD | 1x index CAGR | 1x MaxDD |", "|---|---|---|---|---|---|---|---|"]
    fams = {**FAMILIES, **lab8.VB}
    res = {}
    for per, R, years, ts in [("2004–2026", R0, list(range(2004, 2027)), "1995-01-01"),
                              ("2013–2026 real", R0[R0.index >= max(pd.Timestamp("2010-03-12"), inception)], list(range(2013, 2027)), None)]:
        ts = ts or str(R.index[0].date())
        f = {k: v.reindex(R.index) for k, v in f0.items()}
        cache = lab5.build(f, R, fams, overnight=per.endswith("real"))
        pos = {}
        for k in cache:
            fam, cfg = k.split("|", 1)
            fn = lab2.s_overnight if fam == "overnight" else fams[fam][0]
            prm = {a: (float(b) if "." in b else int(b)) for a, b in (kv.split("=") for kv in cfg.split(","))}
            pos[k] = fn(f, **prm).reindex(R.index).fillna(0)
        _, picks = lab2.wf_meta(cache, R, years, "topk_families", 3, train_start=ts)
        daily, on = lab8.portfolio_positions(pos, picks, R.index)
        r, _ = lab12.simulate(daily, on, R, lab9.bars_full(df, R), None, 0.0)
        m = R.index >= pd.Timestamp(f"{years[0]}-01-01")
        s = stats(r[m]); bh = stats(R["r_bull"][m]); ix1 = stats(R["r_sox"][m])
        L.append(f"| {per} | {s['cagr']:+.1%} | {s['maxdd']:.0%} | {s['sharpe']:.2f} | {bh['cagr']:+.1%} | {bh['maxdd']:.0%} | "
                 f"{ix1['cagr']:+.1%} | {ix1['maxdd']:.0%} |")
        res[per] = s
        if per.endswith("real"):
            L.append(f"\n2026 picks: {picks[-1]['chosen']}")
    summary.append((name, res))
    L.append("")


def main(out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    L = ["# Lab 14 — which leveraged ETF? (live method, walk-forward)", ""]
    summary = []
    for name, (idx, bull, bear, v) in ASSETS.items():
        try:
            run_asset(name, idx, bull, bear, v, L, summary)
        except Exception as e:
            L += [f"## {name} — FAILED: {e}", ""]
            print(name, "failed", e)
    L += ["## Ranking (method, out-of-sample)", "", "| ETF | 2004–26 CAGR | MaxDD | Sharpe | 2013–26 CAGR | MaxDD | Sharpe |", "|---|---|---|---|---|---|---|"]
    for name, res in sorted(summary, key=lambda x: -(x[1].get("2004–2026", {}).get("sharpe", 0) + x[1].get("2013–2026 real", {}).get("sharpe", 0))):
        a, b = res.get("2004–2026", {}), res.get("2013–2026 real", {})
        L.append(f"| {name} | {a.get('cagr', 0):+.1%} | {a.get('maxdd', 0):.0%} | {a.get('sharpe', 0):.2f} | "
                 f"{b.get('cagr', 0):+.1%} | {b.get('maxdd', 0):.0%} | {b.get('sharpe', 0):.2f} |")
    text = "\n".join(L) + "\n"; print(text); (out / "lab14_summary.md").write_text(text)


if __name__ == "__main__":
    main()
