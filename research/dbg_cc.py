import json, sys
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trader.covered_call import pick_soxl, sigma_chart, ET
Path("research_out").mkdir(exist_ok=True)
res = pick_soxl(datetime.now(ET))
vm = sigma_chart(res, "research_out/cc_sigma_test.png")
print(json.dumps({k: res[k] for k in ("price", "rv20", "iv_atm", "regime", "events")}, default=str))
print({n: (p["strike"], round(p["otm_pct"], 3), p["mid"]) for n, p in res["picks"].items()})
print(json.dumps(vm, default=float))
