"""cal7 (Dec 29 2026): calibrate option pricing for the strategy lab from today's live SOXL chain.
Implied vol (from bid/ask mids) / 20-day realized vol, by type, moneyness and days to expiry.
Puts carry skew; LEAPS carry lower IV — the lab needs both. One day in a high-vol regime: treat as indicative."""
import json, math, sys
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf
OUT = Path("research_out"); OUT.mkdir(exist_ok=True)
R = 0.04


def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, T, iv, kind):
    d1 = (math.log(S / K) + (R + iv * iv / 2) * T) / (iv * math.sqrt(T)); d2 = d1 - iv * math.sqrt(T)
    c = S * ncdf(d1) - K * math.exp(-R * T) * ncdf(d2)
    return c if kind == "C" else c - S + K * math.exp(-R * T)


def ivsolve(p, S, K, T, kind):
    intr = max(0.0, S - K) if kind == "C" else max(0.0, K * math.exp(-R * T) - S)
    if p <= intr + 1e-4:
        return None
    lo, hi = 0.05, 8.0
    for _ in range(70):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if bs(S, K, T, m, kind) > p else (m, hi)
    return (lo + hi) / 2


tk = yf.Ticker("SOXL")
h = tk.history(period="6mo", auto_adjust=True).dropna(subset=["Close"])
S = float(h["Close"].iloc[-1])
rv20 = float(np.log(h["Close"]).diff().tail(20).std() * math.sqrt(252))
rv60 = float(np.log(h["Close"]).diff().tail(60).std() * math.sqrt(252))
print(f"S={S:.2f} rv20={rv20:.0%} rv60={rv60:.0%}")
today = date.today(); rows = []
for e in tk.options:
    dte = (pd.Timestamp(e).date() - today).days
    if dte < 2 or dte > 800:
        continue
    T = dte / 365
    ch = tk.option_chain(e)
    for kind, df in (("C", ch.calls), ("P", ch.puts)):
        for k, b, a, lp in zip(df["strike"], df["bid"], df["ask"], df["lastPrice"]):
            if b > 0 and a > 0 and (a - b) / ((a + b) / 2) <= 0.6:
                p = (a + b) / 2
            elif lp and lp > 0.02:   # after hours: bid/ask often blank -> last trade (noisier)
                p = float(lp)
            else:
                continue
            iv = ivsolve(p, S, k, T, kind)
            if iv:
                rows.append(dict(exp=e, dte=dte, kind=kind, m=k / S, iv=iv))
D = pd.DataFrame(rows)
D["dte_b"] = pd.cut(D["dte"], [0, 10, 20, 45, 120, 250, 800], labels=["1w", "2w", "1m", "3m", "6m", "1y+"])
D["m_b"] = pd.cut(D["m"], [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.6, 9],
                  labels=["<.5", ".5-.6", ".6-.7", ".7-.8", ".8-.9", "ATM", "1.1-1.2", "1.2-1.3", "1.3-1.4", "1.4-1.6", ">1.6"])
t = D.groupby(["kind", "dte_b", "m_b"], observed=True)["iv"].median().unstack("m_b")
print("\nmedian IV / rv20:\n" + (t / rv20).round(2).to_string())
print("\nmedian IV / rv60:\n" + (t / rv60).round(2).to_string())
(OUT / "cal7.json").write_text(json.dumps(dict(S=S, rv20=rv20, rv60=rv60, date=str(today),
    table_rv20=(t / rv20).round(3).reset_index().astype(str).to_dict("records")), indent=1))
