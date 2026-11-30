"""Live paper-trading cycle (runs every 15 min during 4am–8pm ET on weekdays).
Uses the exact decision rules of the backtest: decide on each completed hourly bar,
check stops/targets on every cycle against the live price."""
from __future__ import annotations

import csv
from datetime import timedelta

import pandas as pd

from .backtest import bucket_key
from .broker import make_broker
from .core import STATE, load_config, log_learning, now_et, read_json, session_of, write_json
from .data import aligned_pair, fetch_bars, latest_price
from .learner import load_brain, news_series
from .signals import blend, components, features, next_direction, size_fraction

TRADE_COLS = ["side", "entry_time", "entry_px", "qty", "cost", "pnl", "pnl_pct", "exit_time", "exit_px",
              "reason", "session", "vol_bucket", "raw", "bucket", "broker"]


def default_ledger(cfg) -> dict:
    return {"cash": cfg["starting_balance"], "position": None, "last_bar": None, "last_dir": 0,
            "peak": cfg["starting_balance"], "day": None, "day_start": cfg["starting_balance"],
            "day_blocked": False, "halt_until": None, "scale_until": None,
            "cool_until": None, "cool_dir": 0, "goal_reached": False, "started": now_et().isoformat()}


def _append_csv(name, row: dict, cols):
    p = STATE / name
    new = not p.exists()
    with open(p, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_cycle(force: bool = False) -> dict:
    cfg = load_config()
    bull, bear = cfg["symbols"]["bull"], cfg["symbols"]["bear"]
    now = now_et()
    sess = session_of(now)
    if sess == "closed" and not force:
        print(f"[cycle] market closed ({now:%a %H:%M} ET) — nothing to do")
        return {"status": "closed"}
    if sess != "regular" and not cfg["execution"]["extended_hours"] and not force:
        return {"status": "extended-hours disabled"}

    st = read_json("ledger.json", None) or default_ledger(cfg)
    brain = load_brain()
    p, R = brain["params"], cfg["risk"]
    prices, stamps = {}, {}
    for s in (bull, bear):
        prices[s], stamps[s] = latest_price(s)
    if now - stamps[bull].to_pydatetime() > timedelta(minutes=25) and not force:
        print(f"[cycle] last {bull} trade at {stamps[bull]} is stale (holiday/halt?) — skipping")
        return {"status": "stale"}

    broker = make_broker(cfg)
    from .news import maybe_update_news
    try:
        maybe_update_news(cfg)
    except Exception as e:
        print(f"[news] skipped: {e}")

    pos = st["position"]
    sym_of = {1: bull, -1: bear}

    def equity():
        return st["cash"] + (pos["qty"] * prices[pos["symbol"]] if pos else 0.0)

    today = now.date().isoformat()
    max_dt = int(R.get("max_day_trades", 99))
    st.setdefault("day_trades", [])

    def dt_used():
        import numpy as np
        return sum(1 for x in st["day_trades"] if np.busday_count(x, today) < 5)

    def same_day():
        return bool(pos) and str(pos["entry_time"])[:10] == today

    if st["day"] != today:
        st.update(day=today, day_start=equity(), day_blocked=False)

    def close(reason):
        nonlocal pos
        if same_day():
            protective = reason in ("stop", "target", "daily_loss_limit", "drawdown_halt")
            if dt_used() >= (max_dt if protective else max_dt - 1):
                print(f"[cycle] {reason} exit deferred: would exceed {max_dt} day trades in 5 business days "
                      f"({dt_used()} used) — holding to next session")
                return False
        was_same_day = same_day()
        fill = broker.order(pos["symbol"], "sell", pos["qty"], prices[pos["symbol"]], sess)
        if fill is None:
            print(f"[cycle] sell {pos['symbol']} not filled; will retry next cycle")
            return False
        st["cash"] += fill.qty * fill.price
        pos["pnl"] += fill.qty * (fill.price - pos["basis"])
        pos["qty"] -= fill.qty
        if pos["qty"] > 1e-6:  # partial fill — keep remainder
            return False
        if was_same_day:
            st["day_trades"] = (st["day_trades"] + [today])[-20:]
            log_learning("risk", f"Day trade used ({dt_used()}/{max_dt} in last 5 business days): {reason} exit of same-day {pos['symbol']}")
        row = dict(pos, exit_time=now.isoformat(timespec="seconds"), exit_px=fill.price, reason=reason,
                   pnl_pct=pos["pnl"] / pos["cost"] if pos["cost"] else 0, broker=fill.broker,
                   qty=pos["orig_qty"], entry_px=pos["entry_px"])
        _append_csv("trades.csv", row, TRADE_COLS)
        print(f"[cycle] CLOSED {pos['side']} pnl ${pos['pnl']:.2f} ({reason})")
        pos = st["position"] = None
        return True

    def open_(d, frac, ctx):
        nonlocal pos
        sym = sym_of[d]
        if dt_used() >= max_dt:
            print(f"[cycle] no new entry: {max_dt} day trades already used in the last 5 business days")
            return
        usd = equity() * frac
        if usd < R["min_trade_usd"] or usd > st["cash"] + 1e-6:
            usd = min(usd, st["cash"])
            if usd < R["min_trade_usd"]:
                return
        fill = broker.order(sym, "buy", usd / prices[sym], prices[sym], sess)
        if fill is None:
            print(f"[cycle] buy {sym} not filled")
            return
        st["cash"] -= fill.qty * fill.price
        atr = float(f[f"atr_{'bull' if d > 0 else 'bear'}"].iloc[-1])
        pos = st["position"] = dict(
            symbol=sym, side=sym, dir=d, qty=fill.qty, orig_qty=fill.qty, entry_px=fill.price, basis=fill.price,
            cost=fill.qty * fill.price, pnl=0.0, entry_time=now.isoformat(timespec="seconds"), atr=atr,
            stop=fill.price - p["stop_atr"] * atr, tp=fill.price + p["tp_atr"] * atr, hi=fill.price, **ctx)
        print(f"[cycle] OPENED {sym} {fill.qty:.4f} @ {fill.price:.2f} (stop {pos['stop']:.2f}, target {pos['tp']:.2f})")

    # 1) stop / target on live price
    if pos:
        px = prices[pos["symbol"]]
        pos["hi"] = max(pos["hi"], px)
        pos["stop"] = max(pos["stop"], pos["hi"] - p["stop_atr"] * pos["atr"])
        hit = "stop" if px <= pos["stop"] else ("target" if px >= pos["tp"] else None)
        if hit and close(hit):
            st["cool_until"] = (now + timedelta(hours=p["cooldown"])).isoformat()
            st["cool_dir"], st["last_dir"] = st["last_dir"], 0

    # 2) kill switches
    eq = equity()
    st["peak"] = max(st["peak"], eq)
    if pos and eq < st["day_start"] * (1 - R["daily_loss_limit_pct"]):
        if close("daily_loss_limit"):
            st["day_blocked"] = True
            log_learning("risk", f"Daily loss limit hit ({eq / st['day_start'] - 1:.1%}); flat for the rest of the day")
    if eq < st["peak"] * (1 - R["max_drawdown_halt_pct"]) and not st.get("halt_until"):
        if pos:
            close("drawdown_halt")
        st["halt_until"] = (now + timedelta(days=7)).isoformat()
        st["scale_until"] = (now + timedelta(days=35)).isoformat()
        st["peak"] = equity()
        log_learning("risk", "Drawdown halt: paused 5 trading days, then half size for ~5 weeks")
    if st.get("halt_until") and now.isoformat() > st["halt_until"]:
        st["halt_until"] = None

    # 3) decide on newest completed hourly bar
    bars = fetch_bars([bull, bear], cfg["data"]["interval"], 150, cfg["data"]["prepost"])
    f = features(aligned_pair(bars, bull, bear))
    f = f[f.index + pd.Timedelta(hours=1) <= now]  # completed bars only
    last_bar = f.index[-1].isoformat()
    decision = None
    if last_bar != st["last_bar"] or force:
        news = news_series()
        comp = components(f, p, news)
        raw = float(blend(comp, brain["weights"]).iloc[-1])
        d = next_direction(raw, st["last_dir"], p)
        why = "signal"
        if d and (st.get("halt_until") or st["day_blocked"]):
            d, why = 0, "halted"
        if d and st.get("cool_until") and now.isoformat() < st["cool_until"] and d == st["cool_dir"]:
            d, why = 0, "cooldown"
        vb = f["vol_bucket"].iloc[-1]
        cur = pos["dir"] if pos else 0
        if d and d != cur and bucket_key(sess, vb, d) in set(brain["blocks"]):
            d, why = 0, "blocked_setup"
        scale = 0.5 if st.get("scale_until") and now.isoformat() < st["scale_until"] else 1.0
        from .news import current_event_risk
        if current_event_risk() > 0.6:  # Claude flagged a likely shock (Fed, export rules, mega-cap earnings)
            scale *= 0.5
            why += "+event_risk_half_size"
        frac = size_fraction(d, raw, float(f["rvol"].iloc[-1]), p, R, scale)
        ctx = dict(session=sess, vol_bucket=vb, raw=round(raw, 3), bucket=bucket_key(sess, vb, d) if d else "")
        if pos and d != cur:
            close("flip" if d else "signal")
        if d and not pos:
            open_(d, frac, ctx)
        elif d and pos and pos["dir"] == d:
            cur_frac = pos["qty"] * prices[pos["symbol"]] / max(equity(), 1)
            if abs(frac - cur_frac) > R["rebalance_threshold"]:
                dq = (frac - cur_frac) * equity() / prices[pos["symbol"]]
                side = "buy" if dq > 0 else "sell"
                if side == "sell" and same_day():
                    dq = 0  # a same-day partial sell would count as a day trade
                if side == "buy":
                    dq = min(dq, st["cash"] / prices[pos["symbol"]])
                fill = broker.order(pos["symbol"], side, abs(dq), prices[pos["symbol"]], sess) if abs(dq) > 0 else None
                if fill:
                    if side == "buy":
                        pos["basis"] = (pos["basis"] * pos["qty"] + fill.price * fill.qty) / (pos["qty"] + fill.qty)
                        pos["qty"] += fill.qty
                        pos["orig_qty"] += fill.qty
                        pos["cost"] += fill.qty * fill.price
                        st["cash"] -= fill.qty * fill.price
                    else:
                        pos["qty"] -= fill.qty
                        pos["pnl"] += fill.qty * (fill.price - pos["basis"])
                        st["cash"] += fill.qty * fill.price
        st["last_bar"], st["last_dir"] = last_bar, d
        decision = dict(ts=now.isoformat(timespec="seconds"), bar=last_bar, raw=round(raw, 3), dir=d, frac=round(frac, 3),
                        why=why, **{f"c_{k}": round(float(v), 3) for k, v in comp.iloc[-1].items()})
        _append_csv("signals.csv", decision, list(decision.keys()))

    # 4) record equity
    eq = equity()
    _append_csv("equity.csv", dict(ts=now.isoformat(timespec="seconds"), equity=round(eq, 2), cash=round(st["cash"], 2),
                                   position=pos["symbol"] if pos else "CASH", qty=round(pos["qty"], 6) if pos else 0,
                                   bull_px=prices[bull], bear_px=prices[bear], session=sess, broker=broker.name),
                ["ts", "equity", "cash", "position", "qty", "bull_px", "bear_px", "session", "broker"])
    if eq >= cfg["goal_balance"] and not st["goal_reached"]:
        st["goal_reached"] = now.isoformat()
        log_learning("milestone", f"GOAL REACHED: paper equity ${eq:,.2f} ≥ ${cfg['goal_balance']:,}. Live trading can now be set up.")
    st["position"] = pos
    st["updated"] = now.isoformat(timespec="seconds")
    st["broker"] = broker.name
    write_json("ledger.json", st)
    print(f"[cycle] {sess} equity ${eq:,.2f} position {pos['symbol'] if pos else 'CASH'} decision {decision}")
    return {"status": "ok", "equity": eq, "decision": decision}
