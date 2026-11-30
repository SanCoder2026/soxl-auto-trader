"""Features and the strategy ensemble. Every strategy outputs a score in [-1, 1]:
+1 = fully bullish (hold SOXL), -1 = fully bearish (hold SOXS), 0 = cash."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .core import session_of

STRATEGIES = ["trend", "breakout", "meanrev", "regime", "news"]

DEFAULT_PARAMS = {
    "trend_fast": 8, "trend_slow": 40, "trend_k": 1.0,
    "brk_n": 48,
    "rsi_n": 14, "rsi_lo": 25, "rsi_hi": 75, "mr_hold": 6,
    "reg_n": 200, "reg_k": 3.0,
    "enter_th": 0.35, "exit_th": 0.10, "short_mult": 0.7,
    "stop_atr": 2.5, "tp_atr": 6.0, "cooldown": 4,
}

SPACE = {
    "trend_fast": [4, 6, 8, 12, 16], "trend_slow": [24, 32, 40, 64, 96], "trend_k": [0.5, 1.0, 2.0],
    "brk_n": [16, 24, 48, 80, 120],
    "rsi_n": [7, 14, 21], "rsi_lo": [15, 20, 25, 30], "rsi_hi": [70, 75, 80, 85], "mr_hold": [3, 6, 12],
    "reg_n": [120, 200, 320, 480], "reg_k": [2.0, 3.0, 5.0],
    "enter_th": [0.2, 0.3, 0.35, 0.45, 0.55], "exit_th": [0.0, 0.05, 0.1, 0.2], "short_mult": [0.0, 0.4, 0.7, 1.0],
    "stop_atr": [1.5, 2.0, 2.5, 3.5, 5.0], "tp_atr": [3.0, 4.0, 6.0, 10.0, 99.0], "cooldown": [0, 2, 4, 8],
}


def sample_params(rng: random.Random) -> dict:
    p = {k: rng.choice(v) for k, v in SPACE.items()}
    if p["trend_fast"] >= p["trend_slow"]:
        p["trend_slow"] = SPACE["trend_slow"][-1]
    if p["exit_th"] >= p["enter_th"]:
        p["exit_th"] = 0.0
    return p


def _atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def bars_per_day(idx: pd.DatetimeIndex) -> float:
    return float(pd.Series(1, index=idx).groupby(idx.date).sum().median())


def features(pair: pd.DataFrame) -> pd.DataFrame:
    f = pair.copy()
    c = f["bull_close"]
    bpd = bars_per_day(f.index)
    f["atr_bull"] = _atr(f["bull_high"], f["bull_low"], c)
    f["atr_bear"] = _atr(f["bear_high"], f["bear_low"], f["bear_close"])
    f["ret"] = c.pct_change().fillna(0)
    f["rvol"] = f["ret"].rolling(int(bpd * 5), min_periods=10).std() * np.sqrt(252 * bpd)
    med = f["rvol"].rolling(int(bpd * 252), min_periods=int(bpd * 20)).median()
    f["vol_bucket"] = np.where(f["rvol"] < 0.8 * med, "low", np.where(f["rvol"] > 1.25 * med, "high", "mid"))
    f["session"] = [session_of(t) for t in f.index]
    f.attrs["bpd"] = bpd
    return f


def components(f: pd.DataFrame, p: dict, news: pd.Series | None = None) -> pd.DataFrame:
    c, atr = f["bull_close"], f["atr_bull"].replace(0, np.nan)
    out = pd.DataFrame(index=f.index)
    # 1. trend: fast/slow EMA spread measured in ATRs
    spread = c.ewm(span=p["trend_fast"]).mean() - c.ewm(span=p["trend_slow"]).mean()
    out["trend"] = np.tanh(spread / (atr * p["trend_k"]))
    # 2. breakout: Donchian channel, holds direction until opposite break
    hi = f["bull_high"].rolling(p["brk_n"]).max().shift(1)
    lo = f["bull_low"].rolling(p["brk_n"]).min().shift(1)
    brk = pd.Series(np.where(c > hi, 1.0, np.where(c < lo, -1.0, np.nan)), index=f.index)
    out["breakout"] = brk.ffill().fillna(0)
    # 3. mean reversion: buy oversold dips in an uptrend, fade overbought rips in a downtrend
    rsi = _rsi(c, p["rsi_n"])
    ema_l = c.ewm(span=p["reg_n"]).mean()
    mr = pd.Series(np.where((rsi < p["rsi_lo"]) & (c > ema_l), 1.0,
                            np.where((rsi > p["rsi_hi"]) & (c < ema_l), -1.0, np.nan)), index=f.index)
    out["meanrev"] = mr.ffill(limit=p["mr_hold"]).fillna(0)
    # 4. regime: slow trend filter
    out["regime"] = np.tanh((c - ema_l) / (atr * p["reg_k"]))
    # 5. news: Claude headline sentiment, forward-filled (0 where no history)
    if news is not None and len(news):
        n = news.copy()
        n.index = pd.to_datetime(n.index)
        n = n.sort_index()
        out["news"] = n.reindex(out.index.union(n.index)).ffill().reindex(out.index).fillna(0).clip(-1, 1)
    else:
        out["news"] = 0.0
    return out.fillna(0)


def blend(comp: pd.DataFrame, weights: dict) -> pd.Series:
    w = pd.Series({k: weights.get(k, 0.0) for k in comp.columns})
    if w.sum() <= 0:
        w[:] = 1.0
    return (comp * w).sum(axis=1) / w.sum()


def next_direction(raw: float, prev_dir: int, p: dict) -> int:
    """Hysteresis: need enter_th to open, fall below exit_th to close."""
    if prev_dir == 1:
        if raw < -p["enter_th"] and p["short_mult"] > 0:
            return -1
        return 1 if raw > p["exit_th"] else 0
    if prev_dir == -1:
        if raw > p["enter_th"]:
            return 1
        return -1 if raw < -p["exit_th"] else 0
    if raw > p["enter_th"]:
        return 1
    if raw < -p["enter_th"] and p["short_mult"] > 0:
        return -1
    return 0


def size_fraction(direction: int, raw: float, rvol: float, p: dict, risk: dict, scale: float = 1.0) -> float:
    if direction == 0:
        return 0.0
    vol = rvol if rvol and np.isfinite(rvol) and rvol > 0 else 1.0
    frac = min(risk["max_position_pct"], risk["vol_target_annual"] / vol) * min(1.0, abs(raw) / max(p["enter_th"], 1e-6))
    if direction < 0:
        frac *= p["short_mult"]
    return float(max(0.0, min(risk["max_position_pct"], frac * scale)))
