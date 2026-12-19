"""PUT3: Santosh's view (Dec 19): assignment is fine - you buy SOXL ~30-40% below the Monday price, and violent drops
tend to rebound, so hold the shares until they recover to the strike. For every assignment in put2 (hold variant),
measure: days until SOXL closes back at/above the strike, deepest further drop before that, and value after 1/3/6 months."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import cc2
OUT = Path("research_out")
h = cc2.load(); C = h["Close"]
days = list(h.index); wk = h["wk"].to_numpy()
first = {}; last = {}
for d, w in zip(days, wk):
    first.setdefault(w, d); last[w] = d
res = {}
for pct in (0.25, 0.30, 0.35, 0.40):
    ev = []
    for w in sorted(first):
        o = h.at[first[w], "Open"]; K = o * (1 - pct); d = last[w]
        if C[d] < K:
            after = C[C.index > d]
            rec = after[after >= K]
            rd = (rec.index[0] - d).days if len(rec) else None
            low = (after[: rec.index[0]] if len(rec) else after).min() if len(after) else C[d]
            def later(n):
                x = after.iloc[n - 1] if len(after) >= n else np.nan
                return round((x / K - 1) * 100, 1)
            ev.append(dict(date=str(d.date()), assigned_at_pct_of_strike=round((C[d] / K - 1) * 100, 1),
                           days_to_recover=rd, deepest_below_strike=round((low / K - 1) * 100, 1),
                           vs_strike_1m=later(21), vs_strike_3m=later(63), vs_strike_6m=later(126)))
    res[f"{pct:.2f}"] = ev
    print(pct, json.dumps(ev))
(OUT / "put3_summary.json").write_text(json.dumps(res, indent=1, default=float))
