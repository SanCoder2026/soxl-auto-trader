import yfinance as yf, pandas as pd, os
os.makedirs("research_out", exist_ok=True)
h = yf.Ticker("SOXL").history(start="2010-03-01", auto_adjust=True); h.index = h.index.tz_localize(None)
g = h.groupby(h.index.to_period("W-FRI"))
w = pd.DataFrame({"open": g["Open"].first(), "close": g["Close"].last(), "high": g["High"].max(), "n": g.size()})
w["move"] = w["close"] / w["open"] - 1; w["hi"] = w["high"] / w["open"] - 1
print("TOP CLOSE MOVES"); print(w.sort_values("move", ascending=False).head(8).round(3).to_string())
print("TOP INTRAWEEK HIGHS"); print(w.sort_values("hi", ascending=False).head(8).round(3).to_string())
print("weeks", len(w), "close>+30%", int((w.move > .3).sum()), "close>+40%", int((w.move > .4).sum()), "high>+45%", int((w.hi > .45).sum()))
open("research_out/dbg_wk.txt", "w").write("ok")
