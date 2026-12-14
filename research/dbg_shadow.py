import os, sys
sys.path.insert(0, "research"); sys.path.insert(0, ".")
import lab
os.makedirs("research_out", exist_ok=True)
df = lab.load(); R = lab.build_returns(df)
x = R[R.index >= "2026-11-20"][["r_sox", "r_bull_real", "r_bull_syn", "r_bear_real", "r_bear_syn"]].round(4)
x["soxl"] = df["soxl"].round(2); x["soxs"] = df["soxs"].round(2)
s = x.to_string(); print(s); open("research_out/dbg_shadow.txt", "w").write(s)
