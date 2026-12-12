"""Seasonal swing windows + month of yearly high/low.
Entry = open of first trading day of month A, exit = close of last trading day of month B.
Out-of-sample check: windows ranked on SOX 1994-2009, then tested on SOX & SOXL 2010-2026."""
import json, os
import numpy as np, pandas as pd, yfinance as yf

os.makedirs("research_out", exist_ok=True)
M = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

def load(tk, start):
    h = yf.Ticker(tk).history(start=start, auto_adjust=True)[["Open", "High", "Low", "Close"]].dropna()
    h.index = h.index.tz_localize(None)
    return h

def window_stats(h, a, b, years):
    rs, dds = [], []
    for y in years:
        ey = y + (1 if b < a else 0)
        seg = h[((h.index.year == y) & (h.index.month >= a)) | ((h.index.year == ey) & (h.index.month <= b))] \
            if b < a else h[(h.index.year == y) & (h.index.month >= a) & (h.index.month <= b)]
        if len(seg) < 15 or seg.index[0].month != a or seg.index[-1].month != b:
            continue
        if seg.index[-1] >= pd.Timestamp.today().normalize() - pd.Timedelta(days=3):
            continue
        r = seg["Close"].iloc[-1] / seg["Open"].iloc[0] - 1
        dd = seg["Low"].min() / seg["Open"].iloc[0] - 1
        rs.append(r); dds.append(dd)
    if not rs:
        return None
    rs = np.array(rs)
    return dict(n=len(rs), win=round((rs > 0).mean() * 100, 1), median=round(np.median(rs) * 100, 1),
                avg=round(rs.mean() * 100, 1), worst=round(rs.min() * 100, 1),
                worst_dd=round(min(dds) * 100, 1), med_dd=round(np.median(dds) * 100, 1))

sox, soxl = load("^SOX", "1994-01-01"), load("SOXL", "2010-03-01")
out = {}

# 1) month of yearly high / low (calendar years complete)
hl = {}
for name, h in [("SOX", sox), ("SOXL", soxl)]:
    hi, lo, rows = [0] * 12, [0] * 12, []
    for y in sorted(set(h.index.year)):
        s = h[h.index.year == y]
        if y == 2010 and name == "SOXL" or y == pd.Timestamp.today().year and name != "X":
            if y == pd.Timestamp.today().year:
                pass  # include current year but flag it
        if len(s) < 200 and y != pd.Timestamp.today().year:
            continue
        mh, ml = s["High"].idxmax().month, s["Low"].idxmin().month
        hi[mh - 1] += 1; lo[ml - 1] += 1
        rows.append((y, M[mh - 1], M[ml - 1], "low first" if s["Low"].idxmin() < s["High"].idxmax() else "high first"))
    hl[name] = dict(high_month=dict(zip(M, hi)), low_month=dict(zip(M, lo)), years=rows)
out["high_low"] = hl

# 2) all windows (A..B, 1-8 months long) ranked in-sample on SOX 1994-2009, tested 2010+
res = []
for a in range(1, 13):
    for L in range(1, 9):
        b = (a + L - 1 - 1) % 12 + 1
        ins = window_stats(sox, a, b, range(1994, 2010))
        oos_sox = window_stats(sox, a, b, range(2010, 2027))
        oos_l = window_stats(soxl, a, b, range(2010, 2027))
        if ins and oos_l:
            res.append(dict(win=f"{M[a-1]}->{M[b-1]}", months=L, sox_94_09=ins, sox_10_26=oos_sox, soxl_10_26=oos_l))
out["windows"] = res

# 3) the user's idea + best in-sample pair, as a yearly strategy on SOXL (cash otherwise)
def strat(h, wins, years):
    eq, peak, mdd, yr = 1.0, 1.0, 0.0, {}
    for y in years:
        g = 1.0
        for a, b in wins:
            s = window_stats(h, a, b, [y])
            if s is None: continue
            seg = h[(h.index.year == y) & (h.index.month >= a) & (h.index.month <= b)]
            path = seg["Close"] / seg["Open"].iloc[0] * eq * g
            mdd = min(mdd, (path / np.maximum.accumulate(np.maximum(path, peak)) - 1).min())
            g *= 1 + s["avg"] / 100
            peak = max(peak, path.max())
        eq *= g; yr[y] = round((g - 1) * 100, 1)
    n = len(yr)
    return dict(total_x=round(eq, 2), cagr=round((eq ** (1 / n) - 1) * 100, 1), max_dd=round(mdd * 100, 1),
                yrs_up=sum(v > 0 for v in yr.values()), years=n, by_year=yr)

yrs = range(2011, 2026)
cands = {"Mar->May + Sep->Nov": [(3, 5), (9, 11)], "Mar->Jul + Sep->Nov": [(3, 7), (9, 11)],
         "Apr->May + Oct->Nov": [(4, 5), (10, 11)], "Oct->Nov + Feb->May": [(2, 5), (10, 11)],
         "Oct->Dec + Feb->May": [(2, 5), (10, 12)]}
bh = soxl[(soxl.index.year >= 2011) & (soxl.index.year <= 2025)]
out["strategies"] = {k: strat(soxl, v, yrs) for k, v in cands.items()}
c = bh["Close"]
out["strategies"]["buy&hold 2011-2025"] = dict(total_x=round(c.iloc[-1] / bh["Open"].iloc[0], 2),
    cagr=round(((c.iloc[-1] / bh["Open"].iloc[0]) ** (1 / 15) - 1) * 100, 1),
    max_dd=round((c / c.cummax() - 1).min() * 100, 1))
json.dump(out, open("research_out/month2_summary.json", "w"), indent=1, default=str)
print(json.dumps(out["high_low"], default=str)[:3000]); print(json.dumps(out["strategies"], default=str)[:3000])
