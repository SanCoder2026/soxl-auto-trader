"""Synthetic SOXL/SOXS hourly bars built from a real intrabar path (12 sub-steps per bar),
so highs/lows behave like real data. drift=0 gives a pure random walk (no edge should exist)."""
import numpy as np
import pandas as pd


def make_bars(days=500, seed=1, drift=0.0004, sub=12):
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2024-12-02", periods=days, tz="America/New_York"):
        idx += [d + pd.Timedelta(hours=h) for h in range(4, 20)]
    idx = pd.DatetimeIndex(idx)
    n = len(idx)
    regime = np.repeat(rng.choice([-1, 1], size=n // 160 + 1), 160)[:n]
    u = (regime * drift / sub)[:, None] + rng.normal(0, 0.006 / np.sqrt(sub), (n, sub))
    out = {}
    for sym, lev, p0 in (("SOXL", 3, 30.0), ("SOXS", -3, 20.0)):
        path = p0 * np.exp(np.cumsum(np.log1p(lev * u).ravel())).reshape(n, sub)
        o = np.r_[p0, path[:-1, -1]]
        full = np.column_stack([o, path])
        out[sym] = pd.DataFrame({"open": o, "high": full.max(1), "low": full.min(1), "close": path[:, -1],
                                 "volume": 1e6}, index=idx)
    return out
