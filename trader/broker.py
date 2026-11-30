"""Order execution. AlpacaPaperBroker sends real orders to your Alpaca *paper* account;
SimBroker fills internally at the live price plus slippage (used when no Alpaca keys are set).
Either way the bot only ever uses its own $5,000 ledger, not the broker's full balance."""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass


@dataclass
class Fill:
    symbol: str
    side: str      # buy / sell
    qty: float
    price: float
    broker: str


class SimBroker:
    name = "simulator"

    def __init__(self, slip_bps: float):
        self.slip = slip_bps / 1e4

    def order(self, symbol, side, qty, ref_price, session) -> Fill | None:
        px = ref_price * (1 + self.slip if side == "buy" else 1 - self.slip)
        return Fill(symbol, side, round(qty, 6), round(px, 4), self.name)


class _NoStops:
    """Simulator has no resting orders; the 15-minute check is the only breaker."""
    def place_stop(self, symbol, qty, stop_price):
        return None

    def cancel(self, order_id):
        return True

    def order_status(self, order_id):
        return None


SimBroker.place_stop = _NoStops.place_stop
SimBroker.cancel = _NoStops.cancel
SimBroker.order_status = _NoStops.order_status


class AlpacaPaperBroker:
    name = "alpaca-paper"

    def __init__(self, cfg_exec: dict):
        from alpaca.trading.client import TradingClient
        self.c = TradingClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=True)
        self.cfg = cfg_exec

    def _submit(self, symbol, side, qty, ref_price, session):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest
        s = OrderSide.BUY if side == "buy" else OrderSide.SELL
        if session == "regular":
            req = MarketOrderRequest(symbol=symbol, qty=qty, side=s, time_in_force=TimeInForce.DAY)
        else:  # extended hours require limit orders
            off = self.cfg["limit_offset_pct"]
            lim = round(ref_price * (1 + off if side == "buy" else 1 - off), 2)
            req = LimitOrderRequest(symbol=symbol, qty=qty, side=s, time_in_force=TimeInForce.DAY,
                                    limit_price=lim, extended_hours=True)
        return self.c.submit_order(req)

    def order(self, symbol, side, qty, ref_price, session) -> Fill | None:
        qty = round(qty, 6)
        try:
            o = self._submit(symbol, side, qty, ref_price, session)
        except Exception as e:  # e.g. fractional not allowed in this session → retry whole shares
            whole = math.floor(qty)
            print(f"[broker] order rejected ({e}); retrying with {whole} whole shares")
            if whole < 1:
                return None
            o = self._submit(symbol, side, whole, ref_price, session)
        deadline = time.time() + self.cfg["fill_wait_seconds"]
        def st(x):
            return getattr(x.status, "value", str(x.status)).lower()
        while time.time() < deadline:
            o = self.c.get_order_by_id(o.id)
            if st(o) in ("filled", "canceled", "rejected", "expired"):
                break
            time.sleep(2)
        filled = float(o.filled_qty or 0)
        if st(o) != "filled":
            try:
                self.c.cancel_order_by_id(o.id)
            except Exception:
                pass
            o = self.c.get_order_by_id(o.id)
            filled = float(o.filled_qty or 0)
        if filled <= 0:
            return None
        return Fill(symbol, side, filled, float(o.filled_avg_price), self.name)


def _alp_place_stop(self, symbol, qty, stop_price):
    """Resting DAY stop (market) sell. Placed after the close it is queued for the next session.
    Fractional qty is tried first; if rejected, whole shares (the 15-min check covers the remainder)."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest
    for q in (round(qty, 6), math.floor(qty)):
        if q <= 0:
            continue
        try:
            o = self.c.submit_order(StopOrderRequest(symbol=symbol, qty=q, side=OrderSide.SELL,
                                                     time_in_force=TimeInForce.DAY, stop_price=round(stop_price, 2)))
            return {"id": str(o.id), "qty": q, "stop_price": round(stop_price, 2), "symbol": symbol}
        except Exception as e:
            print(f"[broker] stop order qty={q} rejected: {e}")
    return None


def _alp_cancel(self, order_id):
    try:
        self.c.cancel_order_by_id(order_id)
    except Exception as e:
        print(f"[broker] cancel {order_id}: {e}")
    for _ in range(10):  # wait until the shares are released
        st = self.order_status(order_id)
        if not st or st["status"] in ("canceled", "filled", "expired", "rejected"):
            return st
        time.sleep(1)
    return self.order_status(order_id)


def _alp_status(self, order_id):
    try:
        o = self.c.get_order_by_id(order_id)
        return {"status": getattr(o.status, "value", str(o.status)).lower(), "filled_qty": float(o.filled_qty or 0),
                "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else None}
    except Exception as e:
        print(f"[broker] status {order_id}: {e}")
        return None


AlpacaPaperBroker.place_stop = _alp_place_stop
AlpacaPaperBroker.cancel = _alp_cancel
AlpacaPaperBroker.order_status = _alp_status


def make_broker(cfg: dict):
    from .core import has_alpaca
    if has_alpaca():
        return AlpacaPaperBroker(cfg["execution"])
    return SimBroker(cfg["costs"]["slippage_bps_extended"])
