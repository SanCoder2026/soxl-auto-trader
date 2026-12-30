"""CC8 (Dec 29 2026): Santosh's LEAPS plan, backtested from every month-start 2011-2024.
  Buy a ~13-month call (expiry ~56 weeks out, like Jan 2028 from Dec 2026) at the 52-week-low strike (lowest close of the past 252 days).
  Sell weekly calls on it at the 25/30/35 rule (roll up when an open >= 90% of the strike; roll down Mon-Wed).
  Exit (whole position closed at that close) when EITHER:
    (a) total P/L >= +100% of the LEAPS cost  (call income so far + LEAPS value - cost), or
    (b) SOXL closes at or above its 52-week high (highest close of the past 252 days), or
    (c) 30 calendar days before LEAPS expiry (time-out; his plan doesn't say - forced exit to avoid expiry).
Pricing = cc7 (blend scenario calibrated to today's chain; LEAPS IV at 1y ~0.9 today = his $22.80 quote).
Also reports holding 100 shares over the same windows for comparison (per dollar)."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import cc7
cc7.CALL_MULT, cc7.PUT_MULT, cc7.BLEND = 0.75, 1.30, True
_iv = cc7.Book.iv
def _iv_leaps(self, d, kind, S, K, T):   # LEAPS priced like his live quote: Jan 2028 $24 call = $22.80 -> 130% IV today
    v = _iv(self, d, kind, S, K, T)
    return v * (0.945 / 0.75) if T > 0.25 else v
cc7.Book.iv = _iv_leaps
OUT = Path("research_out"); OUT.mkdir(exist_ok=True)

H = cc7.load()
H["lo52"] = H["Close"].rolling(252).min().shift(1)
H["hi52"] = H["Close"].rolling(252).max().shift(1)
days, wk, weeks, first, last, prev_ret = cc7.week_info(H)
widx = {w: i for i, w in enumerate(weeks)}
rule = lambda w: 0.25 if prev_ret.get(w, 0) > 0.10 else 0.35 if prev_ret.get(w, 0) < -0.10 else 0.30


def one(entry_d):
    w0 = H.at[entry_d, "wk"]; i0 = widx[w0]
    if i0 + 56 >= len(weeks):
        exp = None
    else:
        exp = last[weeks[i0 + 56]]
    o = H.at[entry_d, "Open"]; K = H.at[entry_d, "lo52"]
    if exp is None or not np.isfinite(K):
        return None
    b = cc7.Book(H); b.cash = 0.0
    b.trade(entry_d, "C", K, exp, 1.0, o, "leaps")
    cost = -b.cash; income = 0.0
    sl = H.loc[entry_d:exp]
    for d in sl.index:
        o, c = H.at[d, "Open"], H.at[d, "Close"]; w = H.at[d, "wk"]; is_first = d == first[w]
        wexp = last[w]; nxt = last[weeks[widx[w] + 1]] if widx[w] + 1 < len(weeks) else None
        pct = rule(w)
        for l in [l for l in b.legs if l["tag"] == "cc"]:
            if o >= 0.9 * l["K"] and nxt is not None and d != l["exp"]:
                b.close_leg(d, l, o); b.trade(d, "C", max(o * (1 + pct), K), nxt, -1.0, o)
            elif o * (1 + pct) < 0.95 * l["K"] and d.weekday() < 3 and d != l["exp"] and w == l["exp"].to_period("W-FRI"):
                b.close_leg(d, l, o); b.trade(d, "C", o * (1 + pct), l["exp"], -1.0, o)
        if is_first and not [l for l in b.legs if l["tag"] == "cc"] and (exp - d).days > 40:
            if b.px(d, "C", o, o * (1 + pct), wexp) > 0.0006 * o:
                b.trade(d, "C", o * (1 + pct), wexp, -1.0, o)
        b.settle(d, c)
        v = b.value(d, c, 0.0)
        pnl = v + cost * 0 - 0  # b.cash started at -cost, so value already = cash flows + LEAPS mark
        ret = v / cost  # v includes -cost in cash: ret = P/L / cost
        hit100 = ret >= 1.0
        hit_hi = c >= H.at[d, "hi52"]
        timeout = (exp - d).days <= 30
        if hit100 or hit_hi or timeout:
            for l in list(b.legs):
                b.close_leg(d, l, c)
            ret = b.cash / cost
            why = "+100%" if hit100 else "52w high" if hit_hi else "time-out"
            sh = H.at[d, "Close"] / H.at[entry_d, "Open"] - 1
            return dict(entry=str(entry_d.date()), exit=str(d.date()), days=(d - entry_d).days, why=why, ret=ret,
                        K_pct=K / H.at[entry_d, "Open"] - 1, cost_pct=cost / H.at[entry_d, "Open"], shares_ret=sh)
    return None


rows = []
for y in range(2011, 2025):
    for m in range(1, 13):
        cand = H.index[(H.index.year == y) & (H.index.month == m)]
        if len(cand):
            r = one(cand[0])
            if r:
                rows.append(r)
D = pd.DataFrame(rows)
D["ann"] = (1 + D["ret"]).clip(lower=1e-9) ** (365 / D["days"].clip(lower=7)) - 1
D["sh_ann"] = (1 + D["shares_ret"]).clip(lower=1e-9) ** (365 / D["days"].clip(lower=7)) - 1
pd.set_option("display.width", 200)
print(f"entries: {len(D)} (monthly, 2011-2024)")
print("\nexit reason:\n" + D["why"].value_counts().to_string())
print("\nby exit reason (median):\n" + D.groupby("why")[["days", "ret", "shares_ret"]].median().round(3).to_string())
print(f"\nwin rate (ret > 0): {(D.ret > 0).mean():.0%}   hit +100%: {(D.why == '+100%').mean():.0%}")
print(f"median return {D.ret.median():+.0%}, mean {D.ret.mean():+.0%}, worst {D.ret.min():+.0%}, 10th pct {D.ret.quantile(0.1):+.0%}")
print(f"median days held {D.days.median():.0f}; lost >50% of cost: {(D.ret < -0.5).mean():.0%}; lost all (< -90%): {(D.ret < -0.9).mean():.0%}")
print(f"strike vs entry price: median {D.K_pct.median():+.0%}; LEAPS cost / share price: median {D.cost_pct.median():.0%}")
print(f"same windows, 100 shares instead: median return {D.shares_ret.median():+.0%}, win rate {(D.shares_ret > 0).mean():.0%}")
print(f"per $ invested, LEAPS plan beat shares in {(D.ret > D.shares_ret).mean():.0%} of entries")
print("\nby entry year (median return, plan vs shares, n):\n" +
      D.assign(y=D.entry.str[:4]).groupby("y").agg(plan=("ret", "median"), shares=("shares_ret", "median"),
                                                     n=("ret", "size"), worst=("ret", "min")).round(2).to_string())
print("\nworst 8 entries:\n" + D.nsmallest(8, "ret")[["entry", "exit", "why", "ret", "shares_ret", "K_pct"]].round(2).to_string())
(OUT / "cc8.json").write_text(D.to_json(orient="records", indent=1))
