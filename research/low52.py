"""low52 (Dec 29 2026): how often did SOXL close below its trailing 52-week low within the next 12 months?
For his Jan 2028 $24 call (strike = current 52-week low). Also: still below it ~13 months later (the expiry),
by calendar year, and for setups like today (price 40-70% above the 52w low and >50% below the 52w high)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import cc7
H = cc7.load()
c = H["Close"]
lo = c.rolling(252).min()
hi = c.rolling(252).max()
fwd_min = c[::-1].rolling(252, min_periods=200).min()[::-1].shift(-1)   # lowest close of the NEXT ~12 months
at13 = c.shift(-273)                                                       # close ~13 months later (expiry)
D = pd.DataFrame({"c": c, "lo": lo, "hi": hi, "fmin": fwd_min, "at13": at13}).dropna()
D["broke"] = D.fmin < D.lo
D["below_at_exp"] = D.at13 < D.lo
D["above_lo"] = D.c / D.lo - 1
D["off_hi"] = D.c / D.hi - 1
D["max_drop_below"] = (D.fmin / D.lo - 1).clip(upper=0)
M = D.groupby(D.index.to_period("M")).head(1)   # one start per month
print(f"monthly starts {M.index[0].date()}..{M.index[-1].date()}: n={len(M)}")
print(f"closed below the starting 52w low within 12 months: {M.broke.mean():.0%}")
print(f"still below it ~13 months later (expiry): {M.below_at_exp.mean():.0%}")
like = M[(M.above_lo.between(0.40, 0.70)) & (M.off_hi <= -0.50)]
print(f"\nlike today (40-70% above the 52w low, >50% below the 52w high): n={len(like)}")
print(f"  broke below within 12 months: {like.broke.mean():.0%}; still below at ~13 months: {like.below_at_exp.mean():.0%}")
print("  " + like[["c", "lo", "above_lo", "off_hi", "broke", "below_at_exp", "max_drop_below"]].round(2).to_string().replace("\n", "\n  "))
print("\nby calendar year: did the year's lowest close go below the previous year's lowest close?")
yl = c.groupby(c.index.year).min()
for y in yl.index[1:]:
    print(f"  {y}: low {yl[y]:.2f} vs prior-year low {yl[y-1]:.2f} -> {'BELOW' if yl[y] < yl[y-1] else 'held'}")
print(f"  share of years below: {(yl.values[1:] < yl.values[:-1]).mean():.0%}")
