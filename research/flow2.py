"""FLOW2: Santosh's pattern. Big money flows into SOXL (stock, or call options), SOXL jumps over the next few days,
then holders cash out and it falls back. Tested on the stock side (2016+) and the options side (2024+, Alpaca).

Stock-side events (known at the close of day t):
  A  MACD bull cross (12/26/9 histogram turns positive) on a day with net money inflow (Chaikin-weighted $vol > 0)
  B  same, with net inflow >= $1B
  C  net inflow >= 2x its 20-day average absolute flow (an unusual inflow day)
Options-side events (2024+): daily SOXL CALL dollar volume (sum of contract close x volume x 100) and the call/put
  dollar ratio. Event D = call $volume >= 2.5x its 20-day average; E = D with calls/puts >= 2.
For each event: SOXL return days 1-3 and 1-5 after (the jump?), then days 6-10 (the cash-out?), vs all days.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)
NOW = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)


def stock_daily():
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    df = c.get_stock_bars(StockBarsRequest(symbol_or_symbols="SOXL", timeframe=TimeFrame.Day,
                                           start=pd.Timestamp("2015-06-01", tz="UTC"), end=NOW,
                                           adjustment=Adjustment.ALL, feed=DataFeed.SIP)).df.reset_index()
    df["d"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    D = df.set_index("d")[["open", "high", "low", "close", "volume", "vwap"]]
    D["dv"] = D["vwap"] * D["volume"]
    clv = ((D["close"] - D["low"]) - (D["high"] - D["close"])) / (D["high"] - D["low"]).replace(0, np.nan)
    D["flow"] = D["dv"] * clv
    e12, e26 = D["close"].ewm(span=12, adjust=False).mean(), D["close"].ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    D["hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    for a, b in ((1, 3), (1, 5), (6, 10)):
        D[f"r{a}_{b}"] = D["close"].shift(-b) / D["close"].shift(-(a - 1)) - 1
    return D


def option_daily():
    """SOXL call/put dollar volume per day, 2024-02+ (Alpaca options history start)."""
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetStatus
    from alpaca.trading.requests import GetOptionContractsRequest
    key, sec = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"]
    tc = TradingClient(key, sec, paper=True)
    oc = OptionHistoricalDataClient(key, sec)
    syms = {}
    for status in (AssetStatus.INACTIVE, AssetStatus.ACTIVE):
        start = pd.Timestamp("2024-02-01")
        while start < pd.Timestamp.now() + pd.Timedelta(days=400):
            end = start + pd.Timedelta(days=30)
            tok = None
            while True:
                req = GetOptionContractsRequest(underlying_symbols=["SOXL"], status=status, limit=10000,
                                                expiration_date_gte=start.date(), expiration_date_lte=end.date(),
                                                page_token=tok)
                try:
                    res = tc.get_option_contracts(req)
                except Exception as e:
                    print("contracts fail", start.date(), str(e)[:100]); break
                for ct in res.option_contracts or []:
                    syms[ct.symbol] = str(ct.type).lower().endswith("call")
                tok = getattr(res, "next_page_token", None)
                if not tok:
                    break
            start = end + pd.Timedelta(days=1)
    print(f"[flow2] option contracts found: {len(syms)}")
    rows = []
    names = list(syms)
    for i in range(0, len(names), 100):
        batch = names[i:i + 100]
        try:
            bars = oc.get_option_bars(OptionBarsRequest(symbol_or_symbols=batch, timeframe=TimeFrame.Day,
                                                        start=pd.Timestamp("2024-02-01", tz="UTC"), end=NOW)).df
        except Exception as e:
            print("bars fail", i, str(e)[:100]); continue
        if bars is None or not len(bars):
            continue
        b = bars.reset_index()
        b["call"] = b["symbol"].map(syms)
        b["dollars"] = b["close"] * b["volume"] * 100
        b["d"] = pd.to_datetime(b["timestamp"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        rows.append(b.groupby(["d", "call"])["dollars"].sum().reset_index())
    if not rows:
        return None
    o = pd.concat(rows).groupby(["d", "call"])["dollars"].sum().unstack(fill_value=0)
    o.columns = ["put_dv" if not c else "call_dv" for c in o.columns]
    return o


def summarize(D, mask, name):
    x = D[mask]
    r = dict(event=name, n=int(mask.sum()))
    for k in ("r1_3", "r1_5", "r6_10"):
        v = x[k].dropna()
        r[f"{k}_avg"] = float(v.mean()) if len(v) else np.nan
        r[f"{k}_up"] = float((v > 0).mean()) if len(v) else np.nan
    # Santosh's full pattern: up in days 1-5 AND down in days 6-10
    v = x[["r1_5", "r6_10"]].dropna()
    r["jump_then_fade"] = float(((v["r1_5"] > 0) & (v["r6_10"] < 0)).mean()) if len(v) else np.nan
    return r


def main():
    D = stock_daily()
    base = D["r1_5"].notna()
    cross = (D["hist"] > 0) & (D["hist"].shift(1) <= 0)
    avgflow = D["flow"].abs().rolling(20).mean()
    rows = [summarize(D, base, "ALL DAYS 2016+ (baseline)"),
            summarize(D, cross, "A0 MACD bull cross (any flow)"),
            summarize(D, cross & (D["flow"] > 0), "A  MACD bull cross + net inflow"),
            summarize(D, cross & (D["flow"] >= 1e9), "B  MACD bull cross + net inflow >= $1B"),
            summarize(D, D["flow"] >= 2 * avgflow, "C  unusual inflow day (>= 2x 20d avg)"),
            summarize(D, (D["flow"] >= 2 * avgflow) & (D["hist"] > 0), "C+ unusual inflow with MACD positive")]
    o = None
    try:
        o = option_daily()
    except Exception as e:
        print("[flow2] options part failed:", e)
    if o is not None and len(o):
        J = D.join(o, how="inner")
        J["call_avg20"] = J["call_dv"].rolling(20).mean()
        J["cp"] = J["call_dv"] / J["put_dv"].replace(0, np.nan)
        base2 = J["r1_5"].notna()
        unusual = J["call_dv"] >= 2.5 * J["call_avg20"]
        rows += [summarize(J, base2, "ALL DAYS 2024+ (options baseline)"),
                 summarize(J, unusual, "D  unusual CALL buying (>= 2.5x 20d avg $)"),
                 summarize(J, unusual & (J["cp"] >= 2), "E  unusual calls AND calls >= 2x puts"),
                 summarize(J, unusual & cross.reindex(J.index).fillna(False), "F  unusual calls + MACD bull cross")]
        print("recent unusual call days:\n",
              (J[unusual][["call_dv", "put_dv", "cp", "r1_5", "r6_10"]].tail(12)
               .assign(call_dv=lambda x: x.call_dv / 1e6, put_dv=lambda x: x.put_dv / 1e6)).round(3).to_string())
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))
    (OUT / "flow2_summary.json").write_text(json.dumps(R.to_dict("records"), default=float, indent=1))


if __name__ == "__main__":
    main()
