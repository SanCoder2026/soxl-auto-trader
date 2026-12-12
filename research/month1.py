"""Seasonality: first trading day's OPEN -> last trading day's CLOSE, per calendar month.
SOXL (since 2010) plus ^SOX (since 1994) as a longer cross-check."""
import json, os
import pandas as pd, yfinance as yf

os.makedirs("research_out", exist_ok=True)
out, md = {}, ["# Month seasonality: first-day open -> last-day close\n"]
M = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

for tk, start in [("SOXL", "2010-03-01"), ("^SOX", "1994-01-01")]:
    h = yf.Ticker(tk).history(start=start, auto_adjust=True)[["Open", "Close"]].dropna()
    h.index = h.index.tz_localize(None)
    g = h.groupby(h.index.to_period("M"))
    r = (g["Close"].last() / g["Open"].first() - 1).dropna()
    r = r[r.index < pd.Timestamp.today().to_period("M")]          # completed months only
    if tk == "SOXL":
        r = r[r.index > pd.Period("2010-03", "M")]                 # skip partial launch month
    rows, years = [], {}
    for m in range(1, 13):
        x = r[r.index.month == m]
        up, dn = x[x > 0], x[x <= 0]
        rows.append(dict(month=M[m-1], n=len(x), up=len(up), down=len(dn),
                         win=round(len(up)/len(x)*100, 1), avg=round(x.mean()*100, 1),
                         median=round(x.median()*100, 1),
                         avg_up=round(up.mean()*100, 1) if len(up) else 0,
                         avg_down=round(dn.mean()*100, 1) if len(dn) else 0,
                         best=round(x.max()*100, 1), worst=round(x.min()*100, 1),
                         last5=[round(v*100, 1) for v in x.tail(5)]))
        years[M[m-1]] = {str(p.year): round(v*100, 1) for p, v in x.items()}
    out[tk] = dict(range=f"{r.index[0]}..{r.index[-1]}", rows=rows, by_year=years)
    md.append(f"\n## {tk} ({r.index[0]} to {r.index[-1]})\n")
    md.append("| Month | N | Up | Down | Win% | Avg% | Median% | AvgUp% | AvgDown% | Best% | Worst% | Last 5 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        md.append(f"| {x['month']} | {x['n']} | {x['up']} | {x['down']} | {x['win']} | {x['avg']} | {x['median']} | "
                  f"{x['avg_up']} | {x['avg_down']} | {x['best']} | {x['worst']} | {x['last5']} |")

json.dump(out, open("research_out/month1_summary.json", "w"), indent=1)
open("research_out/month1_summary.md", "w").write("\n".join(md))
print("\n".join(md))
