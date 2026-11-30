"""Dump research datasets to ./export (uploaded as a workflow artifact, not committed)."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

OUT = Path("export"); OUT.mkdir(exist_ok=True)

# 1) Long daily history from Yahoo (index + context)
for t in ["^SOX", "^VIX", "^IRX", "^GSPC", "^NDX", "SOXX", "SMH", "SOXL", "SOXS", "QQQ", "SPY", "TLT", "HYG", "UUP", "NVDA"]:
    try:
        df = yf.Ticker(t).history(period="max", interval="1d", auto_adjust=True, actions=False)
        df.index = df.index.tz_localize(None) if df.index.tz is not None else df.index
        df.to_csv(OUT / f"yd_{t.replace('^','IDX_')}.csv")
        print("yahoo daily", t, len(df), df.index[0].date())
    except Exception as e:
        print("yahoo fail", t, e)

# 2) Alpaca SIP bars (split-adjusted): daily + hourly since 2016
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
end = datetime.now(timezone.utc) - timedelta(minutes=16)
start = datetime(2016, 1, 1, tzinfo=timezone.utc)
for name, tf, syms in [("ad", TimeFrame.Day, ["SOXL", "SOXS", "SOXX", "SMH", "QQQ", "SPY", "NVDA"]),
                       ("ah", TimeFrame.Hour, ["SOXL", "SOXS", "SOXX"]),
                       ("a15", TimeFrame(15, TimeFrameUnit.Minute), ["SOXL", "SOXS"])]:
    s = start if name != "a15" else end - timedelta(days=3 * 365)
    df = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms, timeframe=tf, start=s, end=end,
                                           adjustment=Adjustment.ALL, feed=DataFeed.SIP)).df
    for sym in syms:
        d = df.xs(sym, level=0)[["open", "high", "low", "close", "volume"]]
        d.index = d.index.tz_convert("America/New_York")
        d.to_csv(OUT / f"{name}_{sym}.csv")
        print("alpaca", name, sym, len(d), d.index[0])
