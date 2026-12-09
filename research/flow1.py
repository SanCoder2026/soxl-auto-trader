"""FLOW1: SOXL money-flow days of $1B or more, and what SOXL did next.

There is no free daily history of SOXL fund flows (creations/redemptions), so we use what trades show:
  * day dollar volume   = sum over regular-session hours of VWAP x volume (Alpaca SIP hourly, 2016+)
  * night dollar volume = after-hours (16:00-20:00) + next pre-market (04:00-09:30)
  * day net money flow  = Chaikin-style: dollar volume x ((close-low)-(high-close))/(high-low)
                          (+ = closed near the high = buying pressure, - = selling pressure)
  * night net flow      = night dollar volume x sign of the overnight move
For each day where a measure is >= +$1B (and <= -$1B for net flows), the forward SOXL return is measured:
next day (close -> next close; for night events, the next session's open -> close and prev close -> close),
and +3 / +5 days. These are compared with all days (the baseline).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)


def hourly():
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    frames = []
    for y in range(2016, 2027):
        r = StockBarsRequest(symbol_or_symbols="SOXL", timeframe=TimeFrame.Hour, start=pd.Timestamp(f"{y}-01-01", tz="UTC"),
                             end=min(pd.Timestamp(f"{y + 1}-01-01", tz="UTC"),
                                     pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)),  # free SIP: 15-min delay
                             adjustment=Adjustment.ALL, feed=DataFeed.SIP)
        df = c.get_stock_bars(r).df
        if len(df):
            frames.append(df.reset_index())
    h = pd.concat(frames)
    h["ts"] = pd.to_datetime(h["timestamp"]).dt.tz_convert("America/New_York")
    h["dv"] = h["vwap"] * h["volume"]  # adjusted price x adjusted volume = actual dollars
    h["d"] = h["ts"].dt.normalize().dt.tz_localize(None)
    hm = h["ts"].dt.hour * 60 + h["ts"].dt.minute
    h["sess"] = np.where((hm >= 570) & (hm < 960), "reg", np.where(hm >= 960, "post", "pre"))
    return h


def main():
    h = hourly()
    reg = h[h["sess"] == "reg"].groupby("d").agg(dv=("dv", "sum"), o=("open", "first"), hi=("high", "max"),
                                                 lo=("low", "min"), c=("close", "last"))
    post = h[h["sess"] == "post"].groupby("d")["dv"].sum()
    pre = h[h["sess"] == "pre"].groupby("d")["dv"].sum()
    D = reg.copy()
    D["post_dv"] = post.reindex(D.index).fillna(0)
    D["pre_next_dv"] = pre.reindex(D.index).fillna(0).shift(-1)  # pre-market of the NEXT session
    D["night_dv"] = D["post_dv"] + D["pre_next_dv"]
    clv = ((D["c"] - D["lo"]) - (D["hi"] - D["c"])) / (D["hi"] - D["lo"]).replace(0, np.nan)
    D["net_flow"] = D["dv"] * clv
    D["next_open"] = D["o"].shift(-1)
    D["night_move"] = D["next_open"] / D["c"] - 1
    D["night_net"] = D["night_dv"] * np.sign(D["night_move"])
    # forward returns (from today's close)
    D["r1"] = D["c"].shift(-1) / D["c"] - 1
    D["r3"] = D["c"].shift(-3) / D["c"] - 1
    D["r5"] = D["c"].shift(-5) / D["c"] - 1
    D["next_oc"] = D["c"].shift(-1) / D["next_open"] - 1  # next session open -> close (after a night event)
    D = D.dropna(subset=["r1"])

    def summ(mask, name):
        x = D[mask]
        row = dict(event=name, days=int(mask.sum()), first=str(x.index.min().date()) if len(x) else None,
                   last=str(x.index.max().date()) if len(x) else None)
        for k in ("r1", "r3", "r5", "next_oc", "night_move"):
            v = x[k].dropna()
            row[f"{k}_avg"] = float(v.mean()) if len(v) else np.nan
            row[f"{k}_median"] = float(v.median()) if len(v) else np.nan
            row[f"{k}_up%"] = float((v > 0).mean()) if len(v) else np.nan
        return row

    B = 1e9
    rows = [summ(D["r1"].notna(), "ALL DAYS (baseline)"),
            summ(D["dv"] >= B, "day dollar volume >= $1B"),
            summ(D["dv"] >= 3 * B, "day dollar volume >= $3B"),
            summ(D["net_flow"] >= B, "day NET INFLOW >= +$1B"),
            summ(D["net_flow"] <= -B, "day NET OUTFLOW <= -$1B"),
            summ(D["night_dv"] >= B, "night dollar volume >= $1B"),
            summ(D["night_net"] >= B, "night NET INFLOW >= +$1B (up overnight)"),
            summ(D["night_net"] <= -B, "night NET OUTFLOW <= -$1B (down overnight)")]
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    cols = ["event", "days", "first", "last", "r1_avg", "r1_median", "r1_up%", "r3_avg", "r3_up%", "r5_avg", "r5_up%",
            "next_oc_avg", "night_move_avg"]
    print(R[cols].round(4).to_string(index=False))
    # by year: how common are $1B days (dollar volume has grown a lot)
    yr = D.groupby(D.index.year).agg(days=("dv", "size"), dv_median=("dv", "median"),
                                     inflow_1b=("net_flow", lambda s: int((s >= B).sum())),
                                     outflow_1b=("net_flow", lambda s: int((s <= -B).sum())),
                                     night_1b=("night_dv", lambda s: int((s >= B).sum())))
    print(yr.to_string())
    big_in = D[D["net_flow"] >= B][["dv", "net_flow", "r1", "r3", "r5"]].tail(15)
    big_night = D[D["night_dv"] >= B][["night_dv", "night_move", "next_oc", "r1", "r3", "r5"]].tail(15)
    print("recent +$1B net inflow days:\n", (big_in / [1e9, 1e9, 1, 1, 1]).round(3).to_string())
    print("recent $1B nights:\n", (big_night / [1e9, 1, 1, 1, 1, 1]).round(3).to_string())
    print("last 5 days:\n", (D[["dv", "net_flow", "night_dv"]].tail(5) / 1e9).round(2).to_string())
    (OUT / "flow1_summary.json").write_text(json.dumps({"events": R.to_dict("records"), "by_year": yr.reset_index().to_dict("records")},
                                                       default=float, indent=1))


if __name__ == "__main__":
    main()
