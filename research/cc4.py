"""CC4: Santosh's proposal (Dec 15 2026): sell at Monday open x 1.35 and roll up only when an open is within 5% of
the strike, vs the current 42% / 10% rule. Uses cc3.simulate (no roll-downs Thu/Fri), 2010-2026 and since 2020/2024."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cc2, cc3
OUT = Path("research_out"); OUT.mkdir(exist_ok=True)
h = cc2.load()
res = {}
for since in ("2010", "2020", "2024"):
    hh = h[h.index >= f"{since}-01-01"]
    for pct in (0.35, 0.38, 0.40, 0.42):
        for near in (0.05, 0.10):
            s = cc3.simulate(hh, pct, no_late_down=True, near=near)
            k = f"{since}|{pct:.2f}|{near:.2f}"
            res[k] = {x: s[x] for x in ("weeks_sold", "assigned", "roll_up", "roll_down", "prem_pct_wk", "assigned_dates")}
            print(k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in res[k].items() if x != "assigned_dates"},
                  res[k]["assigned_dates"][-6:])
(OUT / "cc4_summary.json").write_text(json.dumps(res, indent=1, default=float))
