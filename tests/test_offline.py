import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tests.synth import make_bars
from trader.learner import run_learning
t = time.time()
r = run_learning(bars=make_bars(), seed=7)
print("seconds", round(time.time() - t, 1))
for k in ("full", "oos"):
    m = r[k]
    print(k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in m.items() if x not in ("period_start", "period_end")})
print("weights", r["brain"]["weights"]); print("blocks", r["brain"]["blocks"])
