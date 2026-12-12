"""Nightly options-flow watch (research flow2, Dec 2026): flags UNUSUAL SOXL CALL BUYING.

Unusual = today's SOXL call dollar volume (sum close x volume x 100 over contracts) >= 2.5x its 20-day average.
In flow2 (2024+, n=20 events) such days were followed by +3.2% over days 1-5 and +11.3% over days 6-10, but the
sample is small, so this is tracked as evidence (signal tracker + learning log), not traded on.
Also records the SOXL MACD(12,26,9) bullish cross, which flow2 found useful together with net inflow.
Writes state/flow_watch.csv (one row per day) and state/flow_watch.json (latest day, for the daily updates).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .core import STATE, log_learning, now_et, write_json

LOOKBACK = 45  # calendar days of history needed for a 20-trading-day average


def _option_dollars(start: pd.Timestamp) -> pd.DataFrame | None:
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetStatus
    from alpaca.trading.requests import GetOptionContractsRequest
    key, sec = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
    tc, oc = TradingClient(key, sec, paper=True), OptionHistoricalDataClient(key, sec)
    syms = {}
    for status in (AssetStatus.INACTIVE, AssetStatus.ACTIVE):  # include contracts that expired inside the window
        tok = None
        while True:
            req = GetOptionContractsRequest(underlying_symbols=["SOXL"], status=status, limit=10000,
                                            expiration_date_gte=start.date(),
                                            expiration_date_lte=(pd.Timestamp.now() + pd.Timedelta(days=400)).date(),
                                            page_token=tok)
            res = tc.get_option_contracts(req)
            for ct in res.option_contracts or []:
                syms[ct.symbol] = str(ct.type).lower().endswith("call")
            tok = getattr(res, "next_page_token", None)
            if not tok:
                break
    rows, names = [], list(syms)
    for i in range(0, len(names), 100):
        try:
            b = oc.get_option_bars(OptionBarsRequest(symbol_or_symbols=names[i:i + 100], timeframe=TimeFrame.Day,
                                                     start=start.tz_localize("UTC"))).df
        except Exception as e:
            print("[flow] bars fail", str(e)[:100]); continue
        if b is None or not len(b):
            continue
        b = b.reset_index()
        b["call"] = b["symbol"].map(syms)
        b["dollars"] = b["close"] * b["volume"] * 100
        b["d"] = pd.to_datetime(b["timestamp"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        rows.append(b.groupby(["d", "call"])["dollars"].sum().reset_index())
    if not rows:
        return None
    o = pd.concat(rows).groupby(["d", "call"])["dollars"].sum().unstack(fill_value=0)
    o.columns = ["put_dv" if not c else "call_dv" for c in o.columns]
    return o


def run() -> dict:
    import yfinance as yf
    start = pd.Timestamp(now_et().date()) - pd.Timedelta(days=LOOKBACK)
    o = _option_dollars(start)
    if o is None or "call_dv" not in o:
        print("[flow] no option data"); return {}
    o["call_avg20"] = o["call_dv"].rolling(20, min_periods=15).mean().shift(1)  # vs the PRIOR 20 days
    o["cp"] = o["call_dv"] / o["put_dv"].replace(0, np.nan)
    o["unusual"] = (o["call_dv"] >= 2.5 * o["call_avg20"]).astype(int)
    c = yf.Ticker("SOXL").history(period="6mo", auto_adjust=True)["Close"]
    c.index = c.index.tz_localize(None).normalize()
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    hist = macd - macd.ewm(span=9).mean()
    o["macd_cross_up"] = ((hist > 0) & (hist.shift(1) <= 0)).reindex(o.index).fillna(False).astype(int)
    o = o.dropna(subset=["call_avg20"]).round(3)

    path = STATE / "flow_watch.csv"
    old = pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else pd.DataFrame()
    allrows = pd.concat([old[~old.index.isin(o.index)], o]).sort_index()
    allrows.to_csv(path)
    last = o.iloc[-1]
    d = str(o.index[-1].date())
    latest = {"date": d, "call_dollars": float(last["call_dv"]), "put_dollars": float(last.get("put_dv", 0)),
              "call_vs_20d_avg": round(float(last["call_dv"] / last["call_avg20"]), 2),
              "calls_to_puts": None if pd.isna(last["cp"]) else round(float(last["cp"]), 2),
              "unusual_call_buying": bool(last["unusual"]), "macd_bull_cross": bool(last["macd_cross_up"]),
              "unusual_days_last_10": int(o["unusual"].tail(10).sum())}
    write_json("flow_watch.json", latest)
    if latest["unusual_call_buying"]:
        log_learning("flow", f"Unusual SOXL call buying on {d}: call $volume {latest['call_vs_20d_avg']}x its 20-day avg, "
                     f"calls/puts {latest['calls_to_puts']}" + (" + MACD bull cross" if latest["macd_bull_cross"] else "")
                     + ". In 2024+ history (n=20) such days led to +3% over 1-5 days and +11% over days 6-10; tracking live.",
                     latest)
    print("[flow]", latest)
    return latest
