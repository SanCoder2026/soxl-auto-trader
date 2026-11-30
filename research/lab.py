"""Strategy research lab: many strategy families, honest walk-forward evaluation.

Data (fetched at run time, never committed):
  * ^SOX index daily since 1994 -> synthetic 3x SOXL / -3x SOXS (fees + financing), validated vs real ETFs
  * real SOXL/SOXS daily (open+close) since 2010 for overnight/intraday effects
  * ^VIX, ^IRX (T-bill) for filters and financing
Execution model: signal on day t close (bot decides at 15:45 ET), position earns day t+1 return.
Daily-bar strategies hold >= 1 night, so they use no day trades.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RF = None               # daily T-bill return series; set by build_returns (Sharpe uses EXCESS return)
COST = 0.0010           # per unit of turnover (spread + slippage), conservative for SOXL
FEE_L, FEE_S = 0.0095, 0.0095
TDAYS = 252


# ---------------------------------------------------------------- data
def load(fetch=True, synth_path: str | None = None) -> pd.DataFrame:
    if synth_path:
        return pd.read_pickle(synth_path)
    import yfinance as yf

    def y(t):
        d = yf.Ticker(t).history(period="max", interval="1d", auto_adjust=True, actions=False)
        d.index = pd.to_datetime(d.index.date)
        return d
    sox, vix, irx = y("^SOX"), y("^VIX"), y("^IRX")
    soxl, soxs = y("SOXL"), y("SOXS")
    df = pd.DataFrame({"sox": sox["Close"], "sox_o": sox["Open"], "sox_h": sox["High"], "sox_l": sox["Low"],
                       "vix": vix["Close"], "irx": irx["Close"]}).dropna(subset=["sox"])
    df["vix"] = df["vix"].ffill()
    df["rf"] = (df["irx"].ffill().fillna(2.0) / 100 / TDAYS)
    df = df.join(soxl[["Open", "High", "Low", "Close"]].rename(columns={"Open": "soxl_o", "High": "soxl_h", "Low": "soxl_l", "Close": "soxl"}))
    df = df.join(soxs[["Open", "High", "Low", "Close"]].rename(columns={"Open": "soxs_o", "High": "soxs_h", "Low": "soxs_l", "Close": "soxs"}))
    return df


def build_returns(df: pd.DataFrame) -> pd.DataFrame:
    r = df["sox"].pct_change()
    out = pd.DataFrame(index=df.index)
    out["r_sox"] = r
    # synthetic leveraged ETFs: daily reset, minus fee, minus financing of borrowed 2x (long) / plus T-bill on cash (short)
    out["r_bull_syn"] = 3 * r - 2 * df["rf"] - FEE_L / TDAYS
    out["r_bear_syn"] = -3 * r + df["rf"] - FEE_S / TDAYS
    out["r_bull_real"] = df["soxl"].pct_change()
    out["r_bear_real"] = df["soxs"].pct_change()
    # prefer real ETF returns when they exist (from SOXL inception, Mar 2010)
    real = out["r_bull_real"].notna() & out["r_bear_real"].notna()
    out["r_bull"] = np.where(real, out["r_bull_real"], out["r_bull_syn"])
    out["r_bear"] = np.where(real, out["r_bear_real"], out["r_bear_syn"])
    out["rf"] = df["rf"]
    global RF
    RF = df["rf"]
    # overnight (close->open) and intraday (open->close) legs of real SOXL
    out["on_bull"] = df["soxl_o"] / df["soxl"].shift(1) - 1
    out["id_bull"] = df["soxl"] / df["soxl_o"] - 1
    return out.iloc[1:]


# ---------------------------------------------------------------- features
def feats(df: pd.DataFrame) -> dict:
    c = df["sox"]
    r = c.pct_change()
    f = {"c": c, "r": r, "vix": df["vix"]}
    for n in (10, 20, 50, 100, 150, 200, 250):
        f[f"sma{n}"] = c.rolling(n).mean()
    for n in (10, 20, 60):
        f[f"vol{n}"] = r.rolling(n).std() * np.sqrt(TDAYS)
    for n in (5, 20, 60, 120, 250):
        f[f"mom{n}"] = c / c.shift(n) - 1
    d = c.diff()
    for n in (2, 5, 14):
        up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        f[f"rsi{n}"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["vol20_pct"] = f["vol20"].rolling(750, min_periods=250).rank(pct=True)
    return f


# ---------------------------------------------------------------- strategy families
# each returns a position series in [-1, 1]: +1 = 100% SOXL, -1 = 100% SOXS, 0 = cash; fractional allowed
def s_sma(f, n, short=0.0):
    return pd.Series(np.where(f["c"] > f[f"sma{n}"], 1.0, -short), index=f["c"].index)


def s_cross(f, a, b, short=0.0):
    return pd.Series(np.where(f[f"sma{a}"] > f[f"sma{b}"], 1.0, -short), index=f["c"].index)


def s_mom(f, n, short=0.0):
    return pd.Series(np.where(f[f"mom{n}"] > 0, 1.0, -short), index=f["c"].index)


def s_trend_vol(f, n, vmax, short=0.0):
    """Leverage only in calm uptrends (vol drag kills 3x ETFs in turbulence)."""
    up = f["c"] > f[f"sma{n}"]
    calm = f["vol20_pct"] < vmax
    return pd.Series(np.where(up & calm, 1.0, np.where(~up, -short, 0.0)), index=f["c"].index)


def s_trend_vix(f, n, vix_max, short=0.0):
    up = (f["c"] > f[f"sma{n}"]) & (f["vix"] < vix_max)
    return pd.Series(np.where(up, 1.0, np.where(f["c"] < f[f"sma{n}"], -short, 0.0)), index=f["c"].index)


def s_rsi_dip(f, lo, n_trend, hold):
    """Buy oversold dips inside an uptrend, hold up to `hold` days or until RSI2 > 70."""
    entry = (f["rsi2"] < lo) & (f["c"] > f[f"sma{n_trend}"])
    exit_ = f["rsi2"] > 70
    pos = np.zeros(len(entry)); held = 0
    e, x = entry.values, exit_.values
    for i in range(len(pos)):
        if held:
            held += 1
            if x[i] or held > hold:
                held = 0
        if not held and e[i]:
            held = 1
        pos[i] = 1.0 if held else 0.0
    return pd.Series(pos, index=entry.index)


def s_voltarget(f, n, target, short=0.0):
    """Trend filter + vol-targeted size (fraction of 3x exposure)."""
    base = s_sma(f, n, short)
    size = (target / (3 * f["vol20"])).clip(upper=1.0)
    return (base * size).fillna(0)


def s_dual(f, n_long, n_short, mom_n, short=1.0):
    """Long in uptrend; SOXS only when price < long SMA AND < short SMA AND momentum negative."""
    up = f["c"] > f[f"sma{n_long}"]
    down = (f["c"] < f[f"sma{n_long}"]) & (f["c"] < f[f"sma{n_short}"]) & (f[f"mom{mom_n}"] < 0)
    return pd.Series(np.where(up, 1.0, np.where(down, -short, 0.0)), index=f["c"].index)


FAMILIES = {
    "sma": (s_sma, {"n": [20, 50, 100, 150, 200, 250], "short": [0.0, 0.5, 1.0]}),
    "cross": (s_cross, {"a": [10, 20, 50], "b": [100, 150, 200, 250], "short": [0.0, 1.0]}),
    "mom": (s_mom, {"n": [20, 60, 120, 250], "short": [0.0, 0.5, 1.0]}),
    "trend_vol": (s_trend_vol, {"n": [50, 100, 150, 200], "vmax": [0.5, 0.7, 0.85], "short": [0.0, 0.5]}),
    "trend_vix": (s_trend_vix, {"n": [50, 100, 200], "vix_max": [20, 25, 30, 40], "short": [0.0, 0.5]}),
    "rsi_dip": (s_rsi_dip, {"lo": [5, 10, 20], "n_trend": [100, 200], "hold": [3, 5, 10]}),
    "voltarget": (s_voltarget, {"n": [50, 100, 150, 200], "target": [0.4, 0.6, 0.8], "short": [0.0, 0.5]}),
    "dual": (s_dual, {"n_long": [100, 200], "n_short": [20, 50], "mom_n": [20, 60], "short": [0.5, 1.0]}),
}


def grid(params):
    keys = list(params)
    for vals in itertools.product(*params.values()):
        yield dict(zip(keys, vals))


# ---------------------------------------------------------------- evaluation
def run(pos: pd.Series, R: pd.DataFrame) -> pd.Series:
    """Daily strategy returns: position decided at close t earns t+1; cost on turnover."""
    p = pos.shift(1).fillna(0).clip(-1, 1)
    long, short = p.clip(lower=0), (-p).clip(lower=0)
    cash = 1 - long - short
    ret = long * R["r_bull"] + short * R["r_bear"] + cash * R["rf"]
    turn = (p.diff().abs()).fillna(0)
    return ret - turn * COST


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {"cagr": np.nan, "maxdd": np.nan, "sharpe": np.nan, "calmar": np.nan}
    eq = (1 + r).cumprod()
    yrs = len(r) / TDAYS
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    ex = r - RF.reindex(r.index).fillna(0) if RF is not None else r  # cash earns rf -> Sharpe 0, not infinite
    sh = ex.mean() / ex.std() * np.sqrt(TDAYS) if ex.std() > 1e-9 else 0.0
    return {"cagr": float(cagr), "maxdd": float(dd), "sharpe": float(sh), "calmar": float(cagr / -dd) if dd < 0 else 0.0,
            "final_x": float(eq.iloc[-1])}


def objective(r: pd.Series) -> float:
    s = stats(r)
    if not np.isfinite(s["cagr"]):
        return -9
    return s["sharpe"] + 0.5 * s["calmar"]  # reward risk-adjusted growth and shallow drawdowns


def walk_forward(sig_cache: dict, R: pd.DataFrame, years: list[int], lookback_years: int | None = None,
                 smooth=True) -> tuple[pd.Series, list]:
    """For each test year Y: pick the config with the best objective on data before Y (anchored or rolling),
    trade it during Y. Concatenated test years = honest out-of-sample record of the *selection rule*."""
    rets, picks = [], []
    keys = list(sig_cache)
    for Y in years:
        tr_end = pd.Timestamp(f"{Y}-01-01")
        tr_start = pd.Timestamp(f"{Y - lookback_years}-01-01") if lookback_years else R.index[0]
        best, best_k = -1e9, None
        for k in keys:
            r = sig_cache[k]["ret"]
            sc = objective(r[(r.index >= tr_start) & (r.index < tr_end)])
            if smooth:  # robustness: average with neighbours' scores (parameter plateau, not a spike)
                nb = sig_cache[k].get("neighbors", [])
                if nb:
                    sc = 0.5 * sc + 0.5 * np.mean([objective(sig_cache[j]["ret"][(sig_cache[j]["ret"].index >= tr_start) &
                                                                                  (sig_cache[j]["ret"].index < tr_end)]) for j in nb])
            if sc > best:
                best, best_k = sc, k
        te = sig_cache[best_k]["ret"]
        rets.append(te[(te.index >= tr_end) & (te.index < pd.Timestamp(f"{Y + 1}-01-01"))])
        picks.append({"year": Y, "pick": best_k, "train_score": round(best, 3)})
    return pd.concat(rets), picks


def neighbors(fam, cfg, params):
    out = []
    for k, vals in params.items():
        i = vals.index(cfg[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                c2 = dict(cfg); c2[k] = vals[j]
                out.append(key(fam, c2))
    return out


def key(fam, cfg):
    return fam + "|" + ",".join(f"{k}={v}" for k, v in cfg.items())


def main(synth_path=None, out_dir="research_out"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    df = load(synth_path=synth_path)
    R = build_returns(df)
    f = feats(df)
    f = {k: v.reindex(R.index) for k, v in f.items()}
    report = {}

    # --- validate synthetic vs real
    both = R[["r_bull_syn", "r_bull_real", "r_bear_syn", "r_bear_real"]].dropna()
    if len(both) > 250:
        report["synthetic_check"] = {
            "corr_bull": round(float(both.r_bull_syn.corr(both.r_bull_real)), 4),
            "corr_bear": round(float(both.r_bear_syn.corr(both.r_bear_real)), 4),
            "annual_drift_bull": round(float((both.r_bull_real - both.r_bull_syn).mean() * TDAYS), 4),
            "annual_drift_bear": round(float((both.r_bear_real - both.r_bear_syn).mean() * TDAYS), 4)}

    # --- every config of every family
    cache = {}
    for fam, (fn, params) in FAMILIES.items():
        for cfg in grid(params):
            k = key(fam, cfg)
            pos = fn(f, **cfg).reindex(R.index).fillna(0)
            cache[k] = {"fam": fam, "pos": pos, "ret": run(pos, R), "neighbors": neighbors(fam, cfg, params)}
    n_trials = len(cache)
    bh = run(pd.Series(1.0, index=R.index), R)
    bh_sox = R["r_sox"]

    periods = {"1995-2026 (synthetic before 2010)": ("1995-01-01", None), "2010-2026 (real SOXL era)": ("2010-04-01", None),
               "2000-2003 dot-com crash": ("2000-01-01", "2003-01-01"), "2008 crisis": ("2007-10-01", "2009-04-01"),
               "2022 bear": ("2022-01-01", "2023-01-01"), "2024-2026": ("2024-01-01", None)}

    def cut(r, a, b):
        return r[(r.index >= a) & ((r.index < b) if b else True)]

    report["benchmarks"] = {p: {"SOXL_buy_hold": stats(cut(bh, a, b)), "SOX_index_1x": stats(cut(bh_sox, a, b))}
                            for p, (a, b) in periods.items()}

    # --- in-sample leaderboard (biased! shown only to compare with walk-forward)
    ins = sorted(((objective(v["ret"]), k) for k, v in cache.items()), reverse=True)[:15]
    report["in_sample_top15_BIASED"] = [{"cfg": k, "score": round(s, 3), **{x: round(y, 3) for x, y in stats(cache[k]["ret"]).items()}}
                                        for s, k in ins]

    # --- walk-forward per family and across all families (the honest numbers)
    years = list(range(2000, 2027))
    wf = {}
    for fam in FAMILIES:
        sub = {k: v for k, v in cache.items() if v["fam"] == fam}
        r, picks = walk_forward(sub, R, years)
        wf[fam] = (r, picks)
    r_all, picks_all = walk_forward(cache, R, years)
    wf["ALL_FAMILIES_selector"] = (r_all, picks_all)
    r_roll, picks_roll = walk_forward(cache, R, years, lookback_years=8)
    wf["ALL_rolling8y_selector"] = (r_roll, picks_roll)
    # equal-weight ensemble of each family's walk-forward pick (diversification across ideas)
    ens = pd.concat([wf[f_][0] for f_ in FAMILIES], axis=1).mean(axis=1)
    wf["ENSEMBLE_of_families"] = (ens, [])

    report["walk_forward_OOS_2000_2026"] = {}
    for name, (r, picks) in wf.items():
        row = {p: stats(cut(r, a, b)) for p, (a, b) in periods.items() if p != "1995-2026 (synthetic before 2010)"}
        row["2000-2026"] = stats(r)
        report["walk_forward_OOS_2000_2026"][name] = {"stats": row, "last_picks": picks[-5:]}
    report["walk_forward_OOS_2000_2026"]["SOXL_buy_hold"] = {"stats": {"2000-2026": stats(cut(bh, "2000-01-01", None)),
                                                                       "2010-2026 (real SOXL era)": stats(cut(bh, "2010-04-01", None))}}
    report["n_trials"] = n_trials

    # --- overnight vs intraday (real SOXL)
    on, idr = R["on_bull"].dropna(), R["id_bull"].dropna()
    report["overnight_vs_intraday_SOXL"] = {"overnight_close_to_open": stats(on - 2 * 0.0005),
                                            "intraday_open_to_close": stats(idr - 2 * 0.0005),
                                            "overnight_in_uptrend_only": stats((on * (f["c"] > f["sma200"]).shift(1).reindex(on.index).fillna(0)) - 0.001 * (f["c"] > f["sma200"]).shift(1).reindex(on.index).fillna(0))}

    (out / "research.json").write_text(json.dumps(report, indent=1, default=lambda o: round(float(o), 4)))
    eqs = pd.DataFrame({n: (1 + r).cumprod() for n, (r, _) in wf.items()})
    eqs["SOXL_buy_hold"] = (1 + cut(bh, "2000-01-01", None)).cumprod()
    eqs.resample("ME").last().to_csv(out / "walk_forward_equity_monthly.csv")
    lines = ["# Strategy research — walk-forward out-of-sample", "",
             f"{n_trials} configurations across {len(FAMILIES)} families. Each year the selector picks using only prior data.", "",
             "| Strategy | 2000-26 CAGR | MaxDD | Sharpe | 2010-26 CAGR | MaxDD | 2024-26 CAGR |", "|---|---|---|---|---|---|---|"]
    for name, v in report["walk_forward_OOS_2000_2026"].items():
        s = v["stats"].get("2000-2026") or {}
        s10 = v["stats"].get("2010-2026 (real SOXL era)") or {}
        s24 = v["stats"].get("2024-2026") or {}
        line = (f"| {name} | {s.get('cagr', 0):+.1%} | {s.get('maxdd', 0):.0%} | {s.get('sharpe', 0):.2f} | "
                f"{s10.get('cagr', 0):+.1%} | {s10.get('maxdd', 0):.0%} | {s24.get('cagr', float('nan')):+.1%} |")
        lines.append(line); print(line)
    lines += ["", "```json", json.dumps({k: report[k] for k in ("synthetic_check", "overnight_vs_intraday_SOXL")}, indent=1, default=float), "```"]
    (out / "research_summary.md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    main(*sys.argv[1:2])
