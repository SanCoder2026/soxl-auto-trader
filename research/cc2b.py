import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cc2
h = cc2.load()
out = {}
for pct in (0.40, 0.42, 0.45):
    for name, kw in (("full", {}), ("no-roll", dict(roll_down=False, roll_up=False))):
        s = cc2.simulate(h, pct=pct, **kw)
        out[f"{pct}-{name}"] = s
        print(pct, name, "sold", s["weeks_sold"], "assigned", s["assigned"], "rollup", s["roll_up"],
              "prem%/wk", round(float(s["avg_premium_pct_per_week"]) * 100, 3), s["assigned_dates"][:5])
    s = cc2.simulate(h[h.index >= "2024-01-01"], pct=pct)
    print(pct, "full since 2024: assigned", s["assigned"], "rollup", s["roll_up"], "of", s["weeks_sold"],
          "prem%/wk", round(float(s["avg_premium_pct_per_week"]) * 100, 3))
Path("research_out").mkdir(exist_ok=True)
(Path("research_out") / "cc2b.json").write_text(json.dumps(out, default=float))
