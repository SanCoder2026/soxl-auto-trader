"""Market data: hourly bars (yfinance, free) + latest price (Alpaca if keys, else yfinance)."""
from __future__ import annotations

import os
import time

import pandas as pd

from .core import ET, has_alpaca


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(ET)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_bars_alpaca(symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
    """Hourly bars from Alpaca market data (SIP, split/dividend-adjusted, incl. extended hours). History to 2016."""
    from datetime import datetime, timedelta, timezone
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    end = datetime.now(timezone.utc) - timedelta(minutes=16)  # free plan: SIP data older than 15 min
    out = {}
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Hour, start=end - timedelta(days=days),
                                   end=end, adjustment=Adjustment.ALL, feed=feed)
            df = c.get_stock_bars(req).df
            for sym in symbols:
                out[sym] = _norm(df.xs(sym, level=0))
            print(f"[data] alpaca {feed.value}: " + ", ".join(f"{k} {len(v)} bars from {v.index[0].date()}" for k, v in out.items()))
            return out
        except Exception as e:
            print(f"[data] alpaca {feed} bars failed: {e}")
    raise RuntimeError("alpaca bars unavailable")


def fetch_bars(symbols: list[str], interval="1h", days=729, prepost=True, retries=3, long_days: int | None = None) -> dict[str, pd.DataFrame]:
    """Alpaca when keys are set (long history), else yfinance (~2 years of hourly bars)."""
    if has_alpaca():
        try:
            return fetch_bars_alpaca(symbols, long_days or days)
        except Exception as e:
            print(f"[data] falling back to yfinance: {e}")
        days = min(days, 729)
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        for attempt in range(retries):
            try:
                df = yf.Ticker(sym).history(period=f"{days}d", interval=interval, prepost=prepost,
                                             auto_adjust=True, actions=False)
                if len(df):
                    out[sym] = _norm(df)
                    break
            except Exception as e:  # network hiccup / rate limit
                print(f"[data] {sym} attempt {attempt+1} failed: {e}")
            time.sleep(2 * (attempt + 1))
        if sym not in out:
            raise RuntimeError(f"no data for {sym}")
    return out


def aligned_pair(bars: dict[str, pd.DataFrame], bull: str, bear: str) -> pd.DataFrame:
    """One frame with bull_* and bear_* columns on common timestamps."""
    a = bars[bull].add_prefix("bull_")
    b = bars[bear].add_prefix("bear_")
    return a.join(b, how="inner").dropna()


def latest_price(sym: str) -> tuple[float, pd.Timestamp]:
    """Most recent trade price and its timestamp (ET)."""
    if has_alpaca():
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockLatestTradeRequest
            c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
            t = c.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sym))[sym]
            ts = pd.Timestamp(t.timestamp).tz_convert(ET)
            return float(t.price), ts
        except Exception as e:
            print(f"[data] alpaca latest trade failed for {sym}: {e}; using yfinance")
    import yfinance as yf
    df = yf.Ticker(sym).history(period="1d", interval="1m", prepost=True, auto_adjust=True)
    if not len(df):
        df = yf.Ticker(sym).history(period="5d", interval="1m", prepost=True, auto_adjust=True)
    df = _norm(df)
    return float(df["close"].iloc[-1]), df.index[-1]
