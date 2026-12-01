"""Overnight watch: record SOXL/SOXS after-hours (16:00-20:00 ET) and pre-market (04:00-09:30 ET) prices.

Runs every 30 minutes outside regular hours. Watch only: it places no orders. The rows feed research
(lab17) and, once a rule is validated, the morning decision. Free Alpaca plan: SIP data is ~15 min delayed.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from .core import ET, STATE, has_alpaca, load_config, now_et, session_of

COLS = ["ts", "session", "symbol", "price", "price_time", "ref_close", "chg_vs_close", "vol_since_close", "feed", "news_score", "news_risk"]


def _bars(symbols, start, end):
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    for feed in (DataFeed.SIP, DataFeed.IEX):
        try:
            df = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                                                   start=start, end=end, adjustment=Adjustment.RAW, feed=feed)).df
            if len(df):
                return df, feed.value
        except Exception as e:
            print(f"[overnight] {feed} bars failed: {e}")
    return pd.DataFrame(), None


def _news():
    p = STATE / "news.csv"
    if not p.exists():
        return None, None
    try:
        n = pd.read_csv(p).iloc[-1]
        return float(n["score"]), float(n["event_risk"])
    except Exception:
        return None, None


def record(force: bool = False) -> dict:
    now = now_et()
    sess = session_of(now)
    if sess not in ("pre", "post") and not force:
        print(f"[overnight] {sess} ({now:%a %H:%M} ET) — nothing to record")
        return {"status": sess}
    if not has_alpaca():
        print("[overnight] no Alpaca keys")
        return {"status": "no-keys"}
    cfg = load_config()
    syms = [cfg["symbols"]["bull"], cfg["symbols"]["bear"]]
    end = datetime.now(timezone.utc) - timedelta(minutes=16)          # free plan: SIP older than 15 min
    df, feed = _bars(syms, end - timedelta(days=5), end)
    if df.empty:
        print("[overnight] no bars")
        return {"status": "no-data"}
    score, risk = _news()
    rows = []
    for s in syms:
        b = df.xs(s, level=0).copy()
        b.index = b.index.tz_convert(ET)
        m = b.index.hour * 60 + b.index.minute
        reg = b[(m >= 570) & (m < 960)]
        if reg.empty:
            continue
        ref_t = reg.index[-1]
        ref = float(reg.close.iloc[-1])                                  # latest regular-session close
        after = b[b.index > ref_t]
        last = after if len(after) else reg
        px, pt = float(last.close.iloc[-1]), last.index[-1]
        rows.append({"ts": now.isoformat(timespec="seconds"), "session": sess, "symbol": s, "price": round(px, 4),
                     "price_time": pt.isoformat(), "ref_close": round(ref, 4), "chg_vs_close": round(px / ref - 1, 5),
                     "vol_since_close": int(after.volume.sum()) if len(after) else 0, "feed": feed,
                     "news_score": score, "news_risk": risk})
    out = STATE / "overnight.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(out, mode="a", header=not out.exists(), index=False)
    for r in rows:
        print(f"[overnight] {r['symbol']} {r['price']:.2f} at {r['price_time'][11:16]} ET ({r['chg_vs_close']:+.2%} vs close {r['ref_close']:.2f})")
    return {"status": "ok", "rows": rows}
