"""Biggest SOXL single-day jumps (split-adjusted), since Mar 2010."""
import json, os
import pandas as pd, yfinance as yf
os.makedirs("research_out", exist_ok=True)
h = yf.Ticker("SOXL").history(start="2010-03-01", auto_adjust=True)[["Open", "High", "Low", "Close"]].dropna()
h.index = h.index.tz_localize(None)
d = pd.DataFrame({"oc": h.Close / h.Open - 1, "cc": h.Close / h.Close.shift() - 1,
                  "oh": h.High / h.Open - 1, "gap": h.Open / h.Close.shift() - 1})
wk = h.groupby(h.index.to_period("W-FRI")).agg(o=("Open", "first"), hi=("High", "max"), c=("Close", "last"))
w = pd.DataFrame({"week_oc": wk.c / wk.o - 1, "week_ohigh": wk.hi / wk.o - 1})
out = {"days": len(d), "range": f"{d.index[0].date()}..{d.index[-1].date()}"}
for col, name in [("oc", "open_to_close"), ("cc", "close_to_close"), ("oh", "open_to_high"), ("gap", "gap_up_open")]:
    s = d[col].dropna()
    out[name] = {"max": round(s.max() * 100, 1), "max_date": str(s.idxmax().date()),
                 "count": {t: int((s >= t / 100).sum()) for t in (15, 20, 25, 30, 35, 40)},
                 "top10": [(str(i.date()), round(v * 100, 1)) for i, v in s.nlargest(10).items()],
                 "worst": round(s.min() * 100, 1), "worst_date": str(s.idxmin().date())}
for col in ("week_oc", "week_ohigh"):
    s = w[col].dropna()
    out[col] = {"max": round(s.max() * 100, 1), "count": {t: int((s >= t / 100).sum()) for t in (20, 30, 35, 40, 45)},
                "weeks": len(s), "top10": [(str(i.end_time.date()), round(v * 100, 1)) for i, v in s.nlargest(10).items()]}
json.dump(out, open("research_out/jump1_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
