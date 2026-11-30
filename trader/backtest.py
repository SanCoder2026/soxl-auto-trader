"""Bar-by-bar simulator. The same decision rules are used live (see engine.py), so the backtest
and the paper account trade the same way. Decisions are made on bar close and filled at the
next bar's open, with session-dependent slippage, ATR stops/targets and kill switches."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .signals import blend, components, next_direction, size_fraction


def bucket_key(session: str, vol_bucket: str, direction: int) -> str:
    return f"{session}|{vol_bucket}|{'long' if direction > 0 else 'short'}"


def simulate(f: pd.DataFrame, p: dict, risk: dict, costs: dict, weights: dict,
             start_equity: float = 5000.0, blocks: set | None = None,
             news: pd.Series | None = None, raw: pd.Series | None = None) -> dict:
    blocks = blocks or set()
    if raw is None:
        raw = blend(components(f, p, news), weights)
    n = len(f)
    bpd = f.attrs.get("bpd", 16)
    O = {1: f["bull_open"].values, -1: f["bear_open"].values}
    H = {1: f["bull_high"].values, -1: f["bear_high"].values}
    L = {1: f["bull_low"].values, -1: f["bear_low"].values}
    C = {1: f["bull_close"].values, -1: f["bear_close"].values}
    ATR = {1: f["atr_bull"].values, -1: f["atr_bear"].values}
    rv, rw = f["rvol"].values, raw.values
    sess, vb = f["session"].values, f["vol_bucket"].values
    days = np.array([t.date() for t in f.index])
    slip_r = costs["slippage_bps_regular"] / 1e4
    slip_x = costs["slippage_bps_extended"] / 1e4

    cash, side, qty, basis = start_equity, 0, 0.0, 0.0
    stop = tp = hiw = 0.0
    trade = None
    trades, eq = [], np.empty(n)
    pending = None
    prev_dir, cool_until, cool_dir = 0, -1, 0
    peak, day, day_start, day_blocked = start_equity, None, start_equity, False
    halt_until, scale_until = -1, -1
    max_dt = int(risk.get("max_day_trades", 99))  # day trades allowed per rolling 5 business days
    dts, entry_day = [], None

    def dt_used(i):
        return sum(1 for x in dts if np.busday_count(x, days[i]) < 5)

    def can_close(i, protective):
        """Same-day exits are day trades. Protective exits may use the last one; signal exits may not."""
        if not side or entry_day != days[i]:
            return True
        return dt_used(i) < (max_dt if protective else max_dt - 1)

    def slip(i):
        return slip_r if sess[i] == "regular" else slip_x

    def close_pos(i, px, reason):
        nonlocal cash, side, qty, trade, prev_dir
        fill = px * (1 - slip(i))
        if entry_day == days[i]:
            dts.append(days[i])
        cash += qty * fill
        trade["pnl"] += qty * (fill - basis)
        trade.update(exit_time=f.index[i], exit_px=fill, reason=reason)
        trade["pnl_pct"] = trade["pnl"] / trade["cost"] if trade["cost"] else 0.0
        trades.append(trade)
        side, qty, trade = 0, 0.0, None

    for i in range(n):
        if days[i] != day:
            day, day_blocked = days[i], False
            day_start = cash + (qty * C[side][i - 1] if side and i else 0)
        # 1) execute the order decided on the previous bar's close, at this bar's open
        if pending is not None:
            tdir, tfrac, ctx = pending
            pending = None
            equity_now = cash + (qty * O[side][i] if side else 0)
            if side and tdir != side:
                if can_close(i, bool(ctx.get("protective"))):
                    close_pos(i, O[side][i], ctx.get("protective") or ("signal" if tdir == 0 else "flip"))
                else:
                    tdir = side  # hold overnight rather than burn a day trade
                    tfrac = 0.0
            if tdir != 0 and tfrac > 0:
                target_usd = equity_now * tfrac
                px = O[tdir][i] * (1 + slip(i))
                if side == 0 and target_usd >= risk["min_trade_usd"] and dt_used(i) < max_dt:
                    entry_day = days[i]
                    qty = target_usd / px
                    cash -= qty * px
                    side, basis, hiw = tdir, px, px
                    stop = px - p["stop_atr"] * ATR[tdir][i - 1]
                    tp = px + p["tp_atr"] * ATR[tdir][i - 1]
                    trade = dict(side="SOXL" if tdir > 0 else "SOXS", entry_time=f.index[i], entry_px=px,
                                 cost=qty * px, pnl=0.0, **ctx)
                elif side == tdir:
                    cur_usd = qty * O[side][i]
                    if abs(target_usd - cur_usd) / max(equity_now, 1) > risk["rebalance_threshold"]:
                        dq = (target_usd - cur_usd) / O[side][i]
                        if dq > 0:
                            buy_px = O[side][i] * (1 + slip(i))
                            basis = (basis * qty + buy_px * dq) / (qty + dq)
                            cash -= dq * buy_px
                            trade["cost"] += dq * buy_px
                            qty += dq
                        elif entry_day != days[i]:  # a same-day partial sell would be a day trade
                            sell_px = O[side][i] * (1 - slip(i))
                            cash += -dq * sell_px
                            trade["pnl"] += -dq * (sell_px - basis)
                            qty += dq
        # 2) intrabar stop / target on the held ETF
        if side:
            o, h, l = O[side][i], H[side][i], L[side][i]
            if not can_close(i, True):  # day-trade limit reached: hold to the next session
                hiw = max(hiw, h)
            elif l <= stop:  # stops become market orders: assume extra slippage
                close_pos(i, min(o, stop) * (1 - slip(i)), "stop")
                cool_until, cool_dir = i + p["cooldown"], prev_dir
                prev_dir = 0
            elif h >= tp:
                close_pos(i, max(o, tp), "target")
                cool_until, cool_dir = i + p["cooldown"], prev_dir
                prev_dir = 0
            else:
                hiw = max(hiw, h)
                stop = max(stop, hiw - p["stop_atr"] * ATR[side][i])
        equity = cash + (qty * C[side][i] if side else 0)
        eq[i] = equity
        # 3) kill switches
        peak = max(peak, equity)
        if side and equity < day_start * (1 - risk["daily_loss_limit_pct"]):
            pending, day_blocked = (0, 0.0, {"protective": "daily_loss_limit"}), True
        if equity < peak * (1 - risk["max_drawdown_halt_pct"]) and halt_until < i:
            pending = (0, 0.0, {"protective": "drawdown_halt"}) if side else None
            halt_until, scale_until = i + int(5 * bpd), i + int(25 * bpd)
            peak = equity
        if pending is not None or i == n - 1:
            continue
        # 4) decide on this bar's close
        d = next_direction(rw[i], prev_dir, p)
        if d != 0 and (i < halt_until or day_blocked):
            d = 0
        if d != 0 and i < cool_until and d == cool_dir:
            d = 0
        if d != 0 and d != side and bucket_key(sess[i], vb[i], d) in blocks:
            d = 0
        prev_dir = d
        frac = size_fraction(d, rw[i], rv[i], p, risk, 0.5 if i < scale_until else 1.0)
        if d != side or (d and frac > 0):
            ctx = dict(session=sess[i], vol_bucket=vb[i], raw=round(float(rw[i]), 3),
                       bucket=bucket_key(sess[i], vb[i], d) if d else "")
            if d != side or d != 0:
                pending = (d, frac, ctx)
    if side:
        close_pos(n - 1, C[side][n - 1], "end")
        eq[-1] = cash
    curve = pd.Series(eq, index=f.index)
    return {"equity": curve, "trades": pd.DataFrame(trades), "metrics": metrics(curve, pd.DataFrame(trades), f)}


def metrics(curve: pd.Series, trades: pd.DataFrame, f: pd.DataFrame) -> dict:
    bpd = f.attrs.get("bpd", 16)
    r = curve.pct_change().fillna(0)
    years = max(len(curve) / (bpd * 252), 1e-6)
    sharpe = float(r.mean() / r.std() * np.sqrt(bpd * 252)) if r.std() > 0 else 0.0
    dd = float((curve / curve.cummax() - 1).min())
    bh = f["bull_close"] / f["bull_close"].iloc[0]
    m = {
        "start_equity": float(curve.iloc[0]), "end_equity": float(curve.iloc[-1]),
        "total_return": float(curve.iloc[-1] / curve.iloc[0] - 1),
        "cagr": float((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1),
        "sharpe": sharpe, "max_drawdown": dd,
        "buy_hold_soxl_return": float(bh.iloc[-1] - 1),
        "buy_hold_soxl_max_dd": float((bh / bh.cummax() - 1).min()),
        "trades": int(len(trades)), "period_start": str(curve.index[0]), "period_end": str(curve.index[-1]),
    }
    if len(trades):
        w, lo = trades[trades.pnl > 0], trades[trades.pnl <= 0]
        m.update(win_rate=float(len(w) / len(trades)), avg_win_usd=float(w.pnl.mean()) if len(w) else 0.0,
                 avg_loss_usd=float(lo.pnl.mean()) if len(lo) else 0.0,
                 profit_factor=float(w.pnl.sum() / -lo.pnl.sum()) if len(lo) and lo.pnl.sum() < 0 else float("inf"),
                 largest_win_usd=float(trades.pnl.max()), largest_loss_usd=float(trades.pnl.min()))
    else:
        m.update(win_rate=0.0, avg_win_usd=0.0, avg_loss_usd=0.0, profit_factor=0.0,
                 largest_win_usd=0.0, largest_loss_usd=0.0)
    return m


def score(m: dict) -> float:
    """Objective for learning: risk-adjusted return, penalising deep drawdowns and too few trades."""
    s = m["sharpe"] - 3.0 * max(0.0, -m["max_drawdown"] - 0.35)
    if m["trades"] < 5:
        s -= 1.0
    return float(s)
