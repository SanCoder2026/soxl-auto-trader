import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
os.makedirs("research_out", exist_ok=True)
from datetime import datetime
from trader import covered_call as cc
out, L = cc.put_pick(datetime.now(cc.ET))
s = "\n".join(L) + "\n\n" + str(out); print(s); open("research_out/put_test.txt", "w").write(s)
