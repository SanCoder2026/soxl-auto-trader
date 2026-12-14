import os, sys
sys.path.insert(0, "research"); sys.path.insert(0, ".")
import pandas as pd
from trader import tournament as t
os.makedirs("research_out", exist_ok=True)
df, R, f = t.load_market()
out = []
for k in ["cross|a=50,b=200,short=1.0", "cross|a=50,b=200,short=0.0", "sma|n=50,short=1.0"]:
    fam, cfg = t.parse_key(k)
    p = t.positions(fam, cfg, f); r = t.returns(fam, p, R)
    x = pd.DataFrame({"pos": p, "ret": r, "r_bull": R["r_bull"], "r_bear": R["r_bear"],
                      "sma50": f["sma50"], "sma200": f["sma200"], "c": f["c"]})
    out.append(k + "\n" + x[x.index >= "2026-11-24"].round(4).to_string())
s = "\n\n".join(out); print(s); open("research_out/dbg_shadow.txt", "w").write(s)
