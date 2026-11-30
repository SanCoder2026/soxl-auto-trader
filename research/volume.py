"""Volume / money-flow + MACD strategy families.
Volume comes from the SOXX ETF (daily since 2001; the ^SOX index has no real volume).
Before SOXX data exists these strategies sit in cash."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_soxx() -> pd.DataFrame:
    import yfinance as yf
    d = yf.Ticker("SOXX").history(period="max", interval="1d", auto_adjust=True, actions=False)
    d.index = pd.to_datetime(d.index.date)
    return d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]


def add_feats(f: dict, soxx: pd.DataFrame, index) -> dict:
    s = soxx.reindex(index)
    c, h, l, v = s["close"], s["high"], s["low"], s["volume"].replace(0, np.nan)
    sox = f["c"]
    # MACD on the SOX index
    for a, b, sig in ((8, 21, 5), (12, 26, 9), (19, 39, 9)):
        m = sox.ewm(span=a, adjust=False).mean() - sox.ewm(span=b, adjust=False).mean()
        f[f"macd{a}_{b}"] = m
        f[f"macdsig{a}_{b}_{sig}"] = m.ewm(span=sig, adjust=False).mean()
    # On-Balance Volume
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    f["obv"] = obv
    for n in (20, 50, 100):
        f[f"obv_ma{n}"] = obv.rolling(n).mean()
    # Chaikin money-flow multiplier, CMF and A/D line
    rng = (h - l).replace(0, np.nan)
    mfm = ((c - l) - (h - c)) / rng
    mfv = mfm * v
    for n in (10, 20, 50):
        f[f"cmf{n}"] = mfv.rolling(n).sum() / v.rolling(n).sum()
    ad = mfv.fillna(0).cumsum()
    f["ad"] = ad
    for n in (20, 50):
        f[f"ad_ma{n}"] = ad.rolling(n).mean()
    # Money Flow Index (volume-weighted RSI)
    tp = (h + l + c) / 3
    raw = tp * v
    up = raw.where(tp > tp.shift(1), 0.0)
    dn = raw.where(tp < tp.shift(1), 0.0)
    for n in (5, 14):
        f[f"mfi{n}"] = 100 - 100 / (1 + up.rolling(n).sum() / dn.rolling(n).sum().replace(0, np.nan))
    # volume surge
    f["vratio20"] = v / v.rolling(20).mean()
    f["hi20"] = sox.rolling(20).max().shift(1)
    f["hi50"] = sox.rolling(50).max().shift(1)
    f["has_vol"] = v.ffill(limit=3).notna()  # live: today's volume not final yet
    return f


def _pos(cond, f, short=0.0, down=None):
    down = (~cond) if down is None else down
    out = np.where(cond, 1.0, np.where(down, -short, 0.0))
    return pd.Series(out, index=f["c"].index).where(f["has_vol"], 0.0)


def s_macd(f, cfg, trend, short=0.0):
    a, b, sig = {"fast": (8, 21, 5), "std": (12, 26, 9), "slow": (19, 39, 9)}[cfg]
    m, s = f[f"macd{a}_{b}"], f[f"macdsig{a}_{b}_{sig}"]
    cond = m > s
    if trend:
        cond &= f["c"] > f[f"sma{trend}"]
    return _pos(cond, f, short)


def s_obv(f, n, trend, short=0.0):
    cond = f["obv"] > f[f"obv_ma{n}"]
    if trend:
        cond &= f["c"] > f[f"sma{trend}"]
    return _pos(cond, f, short)


def s_cmf(f, n, th, trend):
    cond = f[f"cmf{n}"] > th
    if trend:
        cond &= f["c"] > f[f"sma{trend}"]
    return _pos(cond, f)


def s_ad(f, n, trend):
    cond = f["ad"] > f[f"ad_ma{n}"]
    if trend:
        cond &= f["c"] > f[f"sma{trend}"]
    return _pos(cond, f)


def s_mfi_dip(f, n, lo, trend, hold):
    """Buy volume-confirmed oversold dips in an uptrend; exit when MFI recovers > 60 or after `hold` days."""
    entry = ((f[f"mfi{n}"] < lo) & (f["c"] > f[f"sma{trend}"])).values
    ex = (f[f"mfi{n}"] > 60).values
    pos = np.zeros(len(entry)); held = 0
    for i in range(len(pos)):
        if held:
            held += 1
            if ex[i] or held > hold:
                held = 0
        if not held and entry[i]:
            held = 1
        pos[i] = 1.0 if held else 0.0
    return pd.Series(pos, index=f["c"].index).where(f["has_vol"], 0.0)


def s_vol_breakout(f, n, surge, hold, trend, lag=0):
    """New n-day high on volume > surge x average; hold `hold` days (renewed by new signals).
    lag=1 uses only yesterday's completed volume/price (live decision at 15:45 can't see today's full volume)."""
    sig = ((f["c"] > f[f"hi{n}"]) & (f["vratio20"] > surge)).shift(lag).fillna(False).to_numpy().copy()
    if trend:
        sig &= (f["c"] > f[f"sma{trend}"]).shift(lag).fillna(False).to_numpy()
    pos = np.zeros(len(sig)); left = 0
    for i in range(len(sig)):
        left = hold if sig[i] else max(left - 1, 0)
        pos[i] = 1.0 if left else 0.0
    return pd.Series(pos, index=f["c"].index).where(f["has_vol"], 0.0)


VOLUME_FAMILIES = {
    "macd": (s_macd, {"cfg": ["fast", "std", "slow"], "trend": [0, 100, 200], "short": [0.0, 0.5]}),
    "obv": (s_obv, {"n": [20, 50, 100], "trend": [0, 100, 200], "short": [0.0, 0.5]}),
    "cmf": (s_cmf, {"n": [10, 20, 50], "th": [-0.05, 0.0, 0.05], "trend": [0, 200]}),
    "ad": (s_ad, {"n": [20, 50], "trend": [0, 100, 200]}),
    "mfi_dip": (s_mfi_dip, {"n": [5, 14], "lo": [10, 20, 30], "trend": [100, 200], "hold": [3, 5, 10]}),
    "vol_breakout": (s_vol_breakout, {"n": [20, 50], "surge": [1.2, 1.5, 2.0], "hold": [5, 10, 20], "trend": [0, 200], "lag": [0, 1]}),
}
