"""CC1: weekly SOXL covered calls - which strike rule avoids assignment and still pays?

Setup (the user's routine): sell calls Monday morning, expiring Friday of the same week, on 1800 SOXL.
A week = first trading day's OPEN (entry) -> last trading day's CLOSE (expiry). Assigned if Fri close > strike.

Rules tested (all use only information known Monday morning):
  fixed  : strike = open * (1 + k), k in 5..40 %
  vol    : strike = open * exp(z * sigma_w), sigma_w = 20-day realized vol scaled to the week, z grid
  vol+   : vol rule, z raised by +0.3 in risk-on weeks (uptrend + last week up) and on chip-earnings / FOMC weeks
Premium: real Alpaca option prices where available (2024-02+, Monday 10:00-11:00 ET trades),
otherwise Black-Scholes with IV = calibrated multiple of realized vol (calibrated on the real-price weeks).
Outcome per week vs just holding: premium - max(0, FriClose - K)  (the upside given up when assigned).
Outputs research_out/cc1_summary.json + cc1_rules.csv
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import lab  # noqa: E402

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)
SQ = math.sqrt


def ncdf(x):
    return 0.5 * (1 + math.erf(x / SQ(2)))


def bs_call(S, K, T, iv, r=0.04):
    if T <= 0 or iv <= 0:
        return max(0.0, S - K)
    d1 = (math.log(S / K) + (r + iv * iv / 2) * T) / (iv * SQ(T))
    d2 = d1 - iv * SQ(T)
    return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)


def implied_vol(price, S, K, T):
    lo, hi = 0.05, 5.0
    if price <= max(0, S - K) + 1e-4:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_call(S, K, T, mid) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- weeks
def build_weeks(df):
    d = df[["soxl_o", "soxl_h", "soxl", "vix", "sox"]].dropna().copy()
    lr = np.log(d["soxl"]).diff()
    d["rv20"] = lr.rolling(20).std() * SQ(252)
    d["sma50"] = d["soxl"].rolling(50).mean()
    d["sma200_sox"] = d["sox"].rolling(200).mean()
    wk = d.index.to_period("W-FRI")
    rows = []
    prev = None
    for p, g in d.groupby(wk):
        if len(g) < 3:
            prev = g; continue
        first, last = g.index[0], g.index[-1]
        if prev is None:
            prev = g; continue
        pl = prev.iloc[-1]
        rows.append(dict(
            week=str(first.date()), expiry=str(last.date()), ndays=len(g),
            open=g["soxl_o"].iloc[0], close=g["soxl"].iloc[-1], high=g["soxl_h"].max(),
            rv20=pl["rv20"], vix=pl["vix"], above50=float(pl["soxl"] > pl["sma50"]),
            sox_up=float(pl["sox"] > pl["sma200_sox"]),
            lastwk=prev["soxl"].iloc[-1] / prev["soxl"].iloc[0] - 1,
        ))
        prev = g
    w = pd.DataFrame(rows).dropna()
    w["T"] = w["ndays"] / 252
    w["sig_w"] = w["rv20"] * np.sqrt(w["T"])
    w["move"] = w["close"] / w["open"] - 1
    return w


def add_events(w):
    try:
        import events
        days = pd.DatetimeIndex(pd.to_datetime(w["week"]).tolist() + pd.to_datetime(w["expiry"]).tolist())
        ev = events.load_events(pd.bdate_range(days.min(), days.max()))
        evd = pd.to_datetime(ev["gap_day"]).dt.normalize()
        flags = []
        for a, b in zip(pd.to_datetime(w["week"]), pd.to_datetime(w["expiry"])):
            m = (evd >= a) & (evd <= b)
            names = set(ev.loc[m, "name"]) | set(ev.loc[m, "type"])
            flags.append(int(bool(names & {"NVDA", "AVGO", "AMD", "MU", "FOMC", "fomc"})))
        w["event"] = flags
    except Exception as e:
        print("[cc1] events failed:", e)
        w["event"] = 0
    return w


# ---------------------------------------------------------------- real option prices (Alpaca, 2024-02+)
def real_premiums(w):
    """Return {(week, strike): premium} from Alpaca option trades on Monday 10-11 ET."""
    out = {}
    try:
        from alpaca.data.historical.option import OptionHistoricalDataClient
        from alpaca.data.requests import OptionBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        oc = OptionHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    except Exception as e:
        print("[cc1] no option client:", e); return out
    recent = w[pd.to_datetime(w["week"]) >= "2024-02-05"]
    n_ok = 0
    for _, r in recent.iterrows():
        exp = pd.Timestamp(r["expiry"])
        mon = pd.Timestamp(r["week"])
        S = r["open"]
        syms = {}
        for k in np.arange(0.0, 0.55, 0.01):
            K = S * (1 + k)
            # SOXL strikes: $0.5 below ~$30? use $1 grid and $0.5 grid both
            for step in (0.5, 1.0):
                Kr = round(round(K / step) * step, 2)
                sym = f"SOXL{exp:%y%m%d}C{int(round(Kr * 1000)):08d}"
                syms[sym] = Kr
        try:
            req = OptionBarsRequest(symbol_or_symbols=list(syms), timeframe=TimeFrame(1, TimeFrameUnit.Hour),
                                    start=(mon + pd.Timedelta(hours=14, minutes=30)).tz_localize("UTC"),
                                    end=(mon + pd.Timedelta(hours=17)).tz_localize("UTC"))
            bars = oc.get_option_bars(req).df
        except Exception as e:
            print("[cc1] bars fail", r["week"], str(e)[:120]); continue
        if bars is None or not len(bars):
            continue
        bars = bars.reset_index()
        for sym, g in bars.groupby("symbol"):
            vw = (g["vwap"] * g["volume"]).sum() / max(g["volume"].sum(), 1)
            out[(r["week"], syms[sym])] = float(vw)
        n_ok += 1
    print(f"[cc1] real-price weeks: {n_ok}, quotes: {len(out)}")
    return out


def calibrate_iv(w, real):
    ratios, rows = [], []
    by = w.set_index("week")
    for (wk, K), px in real.items():
        r = by.loc[wk]
        iv = implied_vol(px, r["open"], K, r["T"])
        if iv and 0.2 < iv < 4:
            k = K / r["open"] - 1
            ratios.append(iv / r["rv20"])
            rows.append(dict(week=wk, k=k, iv=iv, rv=r["rv20"], ratio=iv / r["rv20"], px=px))
    if not rows:
        return 1.1, pd.DataFrame()
    cal = pd.DataFrame(rows)
    return float(np.median(ratios)), cal


# ---------------------------------------------------------------- rules
def evaluate(w, strikes, label, real, iv_mult):
    res = []
    for (i, r), K in zip(w.iterrows(), strikes):
        px = real.get((r["week"], round(K * 2) / 2)) or real.get((r["week"], round(K)))
        src = "real" if px else "bs"
        if not px:
            px = bs_call(r["open"], K, r["T"], r["rv20"] * iv_mult)
        give = max(0.0, r["close"] - K)
        res.append(dict(prem=px / r["open"], give=give / r["open"], assigned=float(r["close"] > K),
                        touched=float(r["high"] > K), src=src, net=(px - give) / r["open"],
                        year=r["week"][:4]))
    d = pd.DataFrame(res)
    return dict(rule=label, weeks=len(d), assign_rate=d["assigned"].mean(), touch_rate=d["touched"].mean(),
                prem_pct_wk=d["prem"].mean(), give_pct_wk=d["give"].mean(), net_pct_wk=d["net"].mean(),
                worst_week_give=d["give"].max(), real_share=(d["src"] == "real").mean(),
                assign_2024p=d.loc[d["year"] >= "2024", "assigned"].mean(),
                net_2024p=d.loc[d["year"] >= "2024", "net"].mean())


def main():
    df = lab.load()
    w = add_events(build_weeks(df))
    w = w[pd.to_datetime(w["week"]) >= "2011-01-01"].reset_index(drop=True)
    print(f"[cc1] weeks: {len(w)}  {w['week'].iloc[0]} .. {w['week'].iloc[-1]}")
    real = real_premiums(w)
    iv_mult, cal = calibrate_iv(w, real)
    if len(cal):
        cal.to_csv(OUT / "cc1_ivcal.csv", index=False)
        # IV skew by moneyness bucket
        cal["kb"] = (cal["k"] * 100 // 5 * 5).astype(int)
        skew = cal.groupby("kb")["ratio"].median().to_dict()
    else:
        skew = {}
    print(f"[cc1] IV/RV median ratio: {iv_mult:.2f}")

    rules = []
    for k in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40]:
        rules.append(evaluate(w, w["open"] * (1 + k), f"fixed {int(k*100)}%", real, iv_mult))
    for z in [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.3]:
        rules.append(evaluate(w, w["open"] * np.exp(z * w["sig_w"]), f"vol z={z}", real, iv_mult))
    for z in [1.0, 1.2, 1.4, 1.6, 1.8]:
        adj = z + 0.3 * ((w["above50"] == 1) & (w["lastwk"] > 0)) + 0.3 * (w["event"] == 1)
        rules.append(evaluate(w, w["open"] * np.exp(adj * w["sig_w"]), f"vol+ z={z}", real, iv_mult))
        adj2 = z + 0.3 * (w["sox_up"] == 1) + 0.3 * (w["event"] == 1)
        rules.append(evaluate(w, w["open"] * np.exp(adj2 * w["sig_w"]), f"vol+trend z={z}", real, iv_mult))
    R = pd.DataFrame(rules)
    R.to_csv(OUT / "cc1_rules.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.round(4).to_string())

    # empirical calibration: realized z of the weekly move -> quantiles (used by the live picker)
    z = np.log(w["close"] / w["open"]) / w["sig_w"]
    qs = {str(q): float(z.quantile(q)) for q in (0.80, 0.85, 0.90, 0.95, 0.97)}
    by_regime = {}
    for name, m in [("uptrend", (w["above50"] == 1) & (w["lastwk"] > 0)), ("event", w["event"] == 1),
                    ("sox_up", w["sox_up"] == 1), ("sox_down", w["sox_up"] == 0), ("all", w["sox_up"] >= 0)]:
        by_regime[name] = {str(q): float(z[m].quantile(q)) for q in (0.85, 0.90, 0.95)} | {"n": int(m.sum())}
    summ = dict(weeks=len(w), iv_over_rv=iv_mult, iv_ratio_by_otm_bucket=skew, z_quantiles=qs, z_by_regime=by_regime,
                real_quotes=len(real), best_by_net=R.sort_values("net_pct_wk", ascending=False).head(5).to_dict("records"),
                rules_under_10pct_assign=R[R["assign_rate"] <= 0.10].sort_values("net_pct_wk", ascending=False).head(6).to_dict("records"))
    (OUT / "cc1_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: summ[k] for k in ("iv_over_rv", "z_quantiles", "z_by_regime")}, indent=1))


if __name__ == "__main__":
    main()
