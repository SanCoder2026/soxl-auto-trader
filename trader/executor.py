"""Daily executor for the tournament bot (runs every 15 min, 9:30–4:00 ET; acts in two windows).

  * close window (15:25–15:59 ET, once a day): compute today's target from the yearly-chosen strategies
    using today's near-close price; hold = daily part + overnight-only part
  * morning window (9:30–10:59 ET, once a day): remove the overnight-only part (bought yesterday, so
    selling is NOT a day trade)
By design this uses no day trades; a guard still enforces max 3 per rolling 5 business days.
"""
from __future__ import annotations

from datetime import time as dtime

import numpy as np
import pandas as pd

from .broker import make_broker
from .core import load_config, log_learning, now_et, read_json, session_of, write_json
from .data import latest_price
from .engine import TRADE_COLS, _append_csv, default_ledger


def _provisional_market(now):
    """Daily history + a provisional 'today' row from the current SOX level (so signals use today's near-close)."""
    import yfinance as yf

    from . import tournament
    df = tournament.lab.load()
    today = pd.Timestamp(now.date())
    if df.index[-1] < today:
        try:
            px = yf.Ticker("^SOX").history(period="1d", interval="5m")["Close"].iloc[-1]
        except Exception:
            soxx_now, _ = latest_price("SOXX")
            prev = yf.Ticker("SOXX").history(period="5d", interval="1d")["Close"]
            px = df["sox"].iloc[-1] * soxx_now / float(prev[prev.index.date < now.date()].iloc[-1])
        row = df.iloc[-1:].copy()
        row.index = [today]
        row["sox"] = float(px)
        df = pd.concat([df, row])
    return tournament.load_market(df)


def _prev_close(sym: str, now) -> float | None:
    """Yesterday's regular-session close."""
    try:
        import yfinance as yf
        h = yf.Ticker(sym).history(period="7d", interval="1d", auto_adjust=False)["Close"]
        h = h[[d.date() < now.date() for d in h.index]]
        return float(h.iloc[-1]) if len(h) else None
    except Exception as e:
        print(f"[daily] prev close unavailable for {sym}: {e}")
        return None


def arm_next_session() -> dict:
    """Run after the close (nightly job): place a DAY stop for the next session at today's close x (1 - day_drop)."""
    cfg = load_config()
    st = read_json("ledger.json", None)
    if not st or not st.get("position"):
        print("[protect] no position — nothing to protect")
        return {"status": "flat"}
    cb = cfg["risk"].get("circuit_breaker", {})
    if not cb.get("day_drop"):
        return {"status": "disabled"}
    broker = make_broker(cfg)
    pos = st["position"]
    now = now_et()
    import yfinance as yf
    h = yf.Ticker(pos["symbol"]).history(period="5d", interval="1d", auto_adjust=False)["Close"]
    ref = float(h.iloc[-1])  # most recent official close
    if st.get("stop_order"):
        res = broker.cancel(st["stop_order"]["id"])
        st["stop_order"] = None
        if res and res.get("filled_qty", 0) > 0:
            print("[protect] previous stop had filled — the next cycle reconciles; not re-arming")
            write_json("ledger.json", st)
            return {"status": "stop-filled"}
    stop_price = ref * (1 - cb["day_drop"])
    st["stop_order"] = broker.place_stop(pos["symbol"], pos["qty"], stop_price)
    st["stop_ref_close"] = ref
    write_json("ledger.json", st)
    msg = (f"armed DAY stop for next session: sell {pos['symbol']} if <= {stop_price:.2f} (close {ref:.2f} -{cb['day_drop']:.0%})"
           if st["stop_order"] else "no resting stop (simulator or rejected) — 15-minute check remains")
    print(f"[protect] {msg}")
    return {"status": "ok", "stop": st["stop_order"]}


def _premarket_0900(symbol: str, now) -> float | None:
    """SOXL price at 09:00 ET today (last pre-market trade by 9:00). Alpaca SIP 5-min bars; fallback: overnight.csv."""
    import os
    from datetime import datetime as _dt, timedelta as _td
    day = now.date()
    t0 = _dt(day.year, day.month, day.day, 4, 0, tzinfo=now.tzinfo); t9 = t0.replace(hour=9)
    try:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
        df = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                                               start=t0, end=t9 - _td(minutes=5), adjustment=Adjustment.RAW, feed=DataFeed.SIP)).df
        if len(df):
            return float(df["close"].iloc[-1])
    except Exception as e:
        print(f"[daily] pre-market bars unavailable: {e}")
    try:
        from .core import STATE
        o = pd.read_csv(STATE / "overnight.csv")
        o = o[(o.symbol == symbol) & (o.session == "pre") & (o.price_time.str[:10] == day.isoformat()) & (o.price_time.str[11:16] <= "09:00")]
        if len(o):
            return float(o.price.iloc[-1])
    except Exception:
        pass
    return None


def run_daily_cycle(force_phase: str | None = None) -> dict:
    cfg = load_config()
    bull, bear = cfg["symbols"]["bull"], cfg["symbols"]["bear"]
    R_ = cfg["risk"]
    now = now_et()
    sess = session_of(now)
    if sess != "regular" and not force_phase:
        print(f"[daily] outside regular hours ({now:%a %H:%M} ET)")
        return {"status": "closed"}
    from .tournament import load_brain, target_from
    brain = load_brain()
    if not brain.get("chosen"):
        print("[daily] no tournament picks yet — run `learn` first")
        return {"status": "no-brain"}

    st = read_json("ledger.json", None) or default_ledger(cfg)
    st.setdefault("day_trades", [])
    prices = {}
    for s in (bull, bear):
        prices[s], ts = latest_price(s)
        if not force_phase and (now - ts.to_pydatetime()).total_seconds() > 25 * 60:
            print(f"[daily] stale price for {s} ({ts}) — holiday/halt? skipping")
            return {"status": "stale"}
    broker = make_broker(cfg)
    try:
        from .news import maybe_update_news
        maybe_update_news(cfg)  # logged as research data; not yet a trading input (no history to validate)
    except Exception as e:
        print(f"[news] skipped: {e}")

    today = now.date().isoformat()
    pos = st["position"]
    max_dt = int(R_.get("max_day_trades", 3))

    def equity():
        return st["cash"] + (pos["qty"] * prices[pos["symbol"]] if pos else 0.0)

    def dt_used():
        return sum(1 for x in st["day_trades"] if np.busday_count(x, today) < 5)

    def bought_today():
        return bool(pos) and str(pos.get("last_buy", pos["entry_time"]))[:10] == today

    def book_sell(qty, price, reason, broker_name):
        """Record a sale in the ledger (used for fills of the resting stop order)."""
        nonlocal pos
        st["cash"] += qty * price
        pos["pnl"] += qty * (price - pos["basis"])
        pos["qty"] -= qty
        if pos["qty"] <= 1e-6:
            _append_csv("trades.csv", dict(pos, exit_time=now.isoformat(timespec="seconds"), exit_px=price, reason=reason,
                                           pnl_pct=pos["pnl"] / pos["cost"] if pos["cost"] else 0, broker=broker_name,
                                           qty=pos["orig_qty"]), TRADE_COLS)
            pos = st["position"] = None

    def disarm():
        """Cancel the resting stop so its shares are free; book it if it had already filled."""
        so = st.get("stop_order")
        if not so:
            return
        res = broker.cancel(so["id"])
        if res and res.get("filled_qty", 0) > 0 and pos:
            book_sell(min(res["filled_qty"], pos["qty"]), res["filled_avg_price"], "circuit_breaker_stop", broker.name)
        st["stop_order"] = None

    def arm(stop_price):
        if pos and stop_price:
            st["stop_order"] = broker.place_stop(pos["symbol"], pos["qty"], stop_price)

    def sell(qty, reason):
        nonlocal pos
        rearm = (st.get("stop_order") or {}).get("stop_price")
        disarm()
        if not pos:
            return True
        qty = min(qty, pos["qty"])
        if bought_today():
            if dt_used() >= max_dt:
                print(f"[daily] sell deferred: day-trade limit ({dt_used()}/{max_dt})")
                if rearm:
                    arm(rearm)
                return False
        was_same_day = bought_today()
        fill = broker.order(pos["symbol"], "sell", qty, prices[pos["symbol"]], sess)
        if not fill:
            return False
        st["cash"] += fill.qty * fill.price
        pos["pnl"] += fill.qty * (fill.price - pos["basis"])
        pos["qty"] -= fill.qty
        if was_same_day:
            st["day_trades"] = (st["day_trades"] + [today])[-20:]
            log_learning("risk", f"Day trade used ({dt_used()}/{max_dt}): {reason}")
        if pos["qty"] <= 1e-6:
            _append_csv("trades.csv", dict(pos, exit_time=now.isoformat(timespec="seconds"), exit_px=fill.price, reason=reason,
                                           pnl_pct=pos["pnl"] / pos["cost"] if pos["cost"] else 0, broker=fill.broker,
                                           qty=pos["orig_qty"]), TRADE_COLS)
            print(f"[daily] CLOSED {pos['symbol']} pnl ${pos['pnl']:.2f} ({reason})")
            pos = st["position"] = None
        if pos and rearm and reason != "circuit_breaker":
            arm(rearm)  # keep the remaining shares protected
        return True

    def buy(sym, usd, ctx):
        nonlocal pos
        usd = min(usd, st["cash"] * 0.995)
        if usd < R_["min_trade_usd"]:
            return
        fill = broker.order(sym, "buy", usd / prices[sym], prices[sym], sess)
        if not fill:
            return
        st["cash"] -= fill.qty * fill.price
        if pos:
            pos["basis"] = (pos["basis"] * pos["qty"] + fill.price * fill.qty) / (pos["qty"] + fill.qty)
            pos["qty"] += fill.qty; pos["orig_qty"] += fill.qty; pos["cost"] += fill.qty * fill.price
        else:
            pos = st["position"] = dict(symbol=sym, side=sym, dir=1 if sym == bull else -1, qty=fill.qty, orig_qty=fill.qty,
                                        entry_px=fill.price, basis=fill.price, cost=fill.qty * fill.price, pnl=0.0,
                                        entry_time=now.isoformat(timespec="seconds"), **ctx)
        pos["last_buy"] = now.isoformat(timespec="seconds")
        print(f"[daily] BUY {sym} {fill.qty:.4f} @ {fill.price:.2f}")

    def rebalance(frac, reason, ctx):
        frac = float(np.clip(frac, -0.98, 0.98))
        sym = bull if frac > 0 else bear
        if pos and (frac == 0 or pos["symbol"] != sym):
            if not sell(pos["qty"], reason):
                return
        if frac == 0:
            return
        target_usd = abs(frac) * equity()
        cur_usd = pos["qty"] * prices[sym] if pos else 0.0
        diff = target_usd - cur_usd
        if abs(diff) < max(R_["min_trade_usd"], 0.02 * equity()):
            return
        if diff > 0:
            buy(sym, diff, ctx)
        else:
            sell(-diff / prices[sym], reason)

    # ---- did the resting Alpaca stop fire? ----
    cb = R_.get("circuit_breaker", {})
    so = st.get("stop_order")
    if so and pos:
        res = broker.order_status(so["id"])
        if res and res["status"] == "filled":
            px_ = res["filled_avg_price"]
            book_sell(min(res["filled_qty"], pos["qty"]), px_, "circuit_breaker_stop", broker.name)
            st["stop_order"] = None
            until = str(np.busday_offset(today, int(cb.get("cooldown_days", 3)), roll="forward"))
            st.update(breaker_until=until, overnight_part=0.0, daily_part=0.0)
            log_learning("risk", f"CIRCUIT BREAKER (Alpaca stop order) filled @ {px_:.2f}; no re-entry until {until}",
                         {"order": so})
            if pos:  # fractional remainder not covered by the stop
                sell(pos["qty"], "circuit_breaker")
        elif res and res["status"] in ("canceled", "expired", "rejected"):
            st["stop_order"] = None
    elif so and not pos:
        st["stop_order"] = None

    # ---- pre-market stop (lab17, 2016-26: CAGR +19.4% -> +21.6%, MaxDD -65% -> -61%, better in both halves) ----
    pm_x = cb.get("premarket_stop")
    if pos and pm_x and pos["symbol"] == bull and st.get("pm_checked") != today and now.time() < dtime(10, 15):
        st["pm_checked"] = today
        prev = _prev_close(bull, now)
        pm = _premarket_0900(bull, now)
        if prev and pm:
            g_ = pm / prev - 1
            print(f"[daily] pre-market check: SOXL {pm:.2f} at 09:00 ({g_:+.1%} vs close {prev:.2f}; stop at -{pm_x:.0%})")
            if g_ <= -pm_x and sell(pos["qty"], "premarket_stop"):
                st.update(overnight_part=0.0, daily_part=0.0)
                log_learning("risk", f"PRE-MARKET STOP: SOXL was {g_:+.1%} vs yesterday's close at 09:00; sold at the open. "
                             "Strategies decide again at today's close.", {"prev_close": prev, "pm_0900": pm})

    # ---- open-gap rule (first check after 9:30) ----
    if pos and cb.get("open_gap") and st.get("gap_checked") != today and now.time() < dtime(10, 15):
        st["gap_checked"] = today
        prev = _prev_close(pos["symbol"], now)
        if prev and prices[pos["symbol"]] <= prev * (1 - cb["open_gap"]):
            g_ = prices[pos["symbol"]] / prev - 1
            sym_ = pos["symbol"]
            if sell(pos["qty"], "open_gap"):
                st.update(overnight_part=0.0, daily_part=0.0)  # don't let the morning unwind buy the daily part back
                log_learning("risk", f"OPEN-GAP RULE: {sym_} opened {g_:+.1%} vs yesterday's close; sold at the open. "
                             "Strategies decide again at today's close.", {"prev_close": prev})

    # ---- 15-minute backup check ----
    if pos and cb.get("day_drop"):
        prev = _prev_close(pos["symbol"], now)
        if prev and prices[pos["symbol"]] <= prev * (1 - cb["day_drop"]):
            drop = prices[pos["symbol"]] / prev - 1
            if sell(pos["qty"] if pos else 0, "circuit_breaker"):
                until = str(np.busday_offset(today, int(cb.get("cooldown_days", 3)), roll="forward"))
                st.update(breaker_until=until, overnight_part=0.0, daily_part=0.0)
                log_learning("risk", f"CIRCUIT BREAKER: {drop:+.1%} vs yesterday's close; sold everything, "
                             f"no re-entry until {until}", {"prev_close": prev, "price": prices.get(bull)})
    # ---- profit ladder on SOXL (checked every cycle) ----
    PL = R_.get("profit_ladder")
    lad = st.setdefault("ladder", {"cap": 1.0, "done": [], "orig": 0.0, "peak": 0.0, "last_sell": None})
    if PL and pos and pos["symbol"] == bull and lad.get("orig", 0) > 0:
        px_ = prices[bull]
        cost_ = pos["basis"]
        lad["peak"] = max(lad.get("peak", 0.0), px_)
        for i, (g, fr) in enumerate(PL["levels"]):
            if pos and i not in lad["done"] and px_ >= cost_ * (1 + g):
                q = min(fr * lad["orig"], pos["qty"])
                if q > 0 and sell(q, f"ladder_+{g:.0%}"):
                    lad["done"].append(i); lad["cap"] = max(lad["cap"] - fr, 0.0); lad["last_sell"] = today
                    log_learning("ladder", f"Profit ladder: SOXL +{px_ / cost_ - 1:.0%} vs cost — sold {fr:.0%} of position",
                                 {"price": px_, "cost": cost_})
        if pos and len(lad["done"]) == len(PL["levels"]) and lad["peak"] >= cost_ * (1 + PL["remainder_floor"]):
            trig = max(cost_ * (1 + PL["remainder_floor"]), lad["peak"] * (1 - PL["trail"]))
            if px_ <= trig and sell(pos["qty"], "ladder_trail"):
                lad["cap"] = 0.0; lad["last_sell"] = today
                log_learning("ladder", f"Ladder remainder sold on pullback from peak {lad['peak']:.2f} (gain kept >= +{PL['remainder_floor']:.0%})")

    t = now.time()
    phase = force_phase
    if not phase:
        if dtime(15, 25) <= t < dtime(16, 0) and st.get("closed_on") != today:
            phase = "close"
        elif dtime(9, 30) <= t < dtime(11, 0) and st.get("unwound_on") != today and st.get("overnight_part"):
            phase = "morning"
    decision = None
    if phase == "close":
        _, R, f = _provisional_market(now)
        tg = target_from(brain["chosen"], f)
        if st.get("breaker_until") and today < st["breaker_until"]:
            tg = dict(tg, daily=0.0, overnight=0.0)
            print(f"[daily] circuit-breaker cooldown until {st['breaker_until']}: staying in cash")
        daily_eff = tg["daily"]
        if PL:
            if tg["daily"] <= 0:  # strategies exited: ladder cycle ends
                lad.update(cap=1.0, done=[], orig=0.0, peak=0.0, last_sell=None)
            elif lad["done"] and lad.get("last_sell") and np.busday_count(lad["last_sell"], today) >= int(PL["reentry_days"]):
                log_learning("ladder", f"Re-entry: {PL['reentry_days']} trading days since last ladder sale and strategies still long — back to full size")
                lad.update(cap=1.0, done=[], orig=0.0, peak=0.0, last_sell=None)
            if lad["done"] and tg["daily"] > 0:
                daily_eff = tg["daily"] * lad["cap"]
        total = daily_eff + tg["overnight"]
        ctx = dict(session=sess, vol_bucket="", raw=round(total, 3), bucket="tournament")
        rebalance(total, "rebalance_close", ctx)
        if PL and pos and pos["symbol"] == bull and total > 0:
            lad["orig"] = max(lad.get("orig", 0.0), pos["qty"] * daily_eff / total)
        tg = dict(tg, daily=daily_eff)
        st.update(closed_on=today, daily_part=tg["daily"], overnight_part=tg["overnight"])
        decision = dict(ts=now.isoformat(timespec="seconds"), phase="close", daily=tg["daily"], overnight=tg["overnight"],
                        total=round(total, 3), parts=str(tg["parts"]))
    elif phase == "morning":
        ctx = dict(session=sess, vol_bucket="", raw=st.get("daily_part", 0), bucket="tournament")
        rebalance(st.get("daily_part", 0.0), "overnight_exit", ctx)
        st.update(unwound_on=today, overnight_part=0.0)
        decision = dict(ts=now.isoformat(timespec="seconds"), phase="morning", daily=st.get("daily_part", 0), overnight=0,
                        total=st.get("daily_part", 0), parts="")
    if decision:
        _append_csv("decisions.csv", decision, list(decision))
        print(f"[daily] {decision}")

    eq = equity()
    st["peak"] = max(st.get("peak", eq), eq)
    _append_csv("equity.csv", dict(ts=now.isoformat(timespec="seconds"), equity=round(eq, 2), cash=round(st["cash"], 2),
                                   position=pos["symbol"] if pos else "CASH", qty=round(pos["qty"], 6) if pos else 0,
                                   bull_px=prices[bull], bear_px=prices[bear], session=sess, broker=broker.name),
                ["ts", "equity", "cash", "position", "qty", "bull_px", "bear_px", "session", "broker"])
    if eq >= cfg["goal_balance"] and not st.get("goal_reached"):
        st["goal_reached"] = now.isoformat()
        log_learning("milestone", f"GOAL REACHED: paper equity ${eq:,.2f}")
    st.update(position=pos, updated=now.isoformat(timespec="seconds"), broker=broker.name, engine="tournament-v2")
    write_json("ledger.json", st)
    print(f"[daily] equity ${eq:,.2f} position {pos['symbol'] if pos else 'CASH'} phase {phase}")
    return {"status": "ok", "equity": eq, "phase": phase}
