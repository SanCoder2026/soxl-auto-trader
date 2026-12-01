import os, numpy as np, yfinance as yf
os.makedirs("research_out", exist_ok=True)
for t in ["SOXL", "^SOX"]:
    h = yf.Ticker(t).history(period="3mo", auto_adjust=True)
    lr = np.log(h["Close"]).diff()
    print(t, "rv20", lr.tail(20).std() * 252 ** 0.5)
    print(h[["Open", "Close"]].tail(25).round(2).assign(r=lr.tail(25).round(3)).to_string())
open("research_out/dbg_vol.txt", "w").write("ok")
