"""CC3b: no roll-down in weeks with NVDA/AVGO/AMD/MU earnings or an FOMC decision (+ none on Thu/Fri)."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import cc3, events  # noqa: E402
h, W = cc3.weekly_features()
ev = events.load_events(pd.DatetimeIndex(h.index))
ev = ev[ev["name"].isin(["NVDA", "AVGO", "AMD", "MU", "FOMC"]) | (ev["type"] == "fomc")]
evd = pd.to_datetime(ev["gap_day"])
wk_of = {d: w for d, w in zip(h.index, h["wk"])}
first = {}
for d, w in zip(h.index, h["wk"]):
    first.setdefault(w, d)
# gap_day = first session after the event, so the event week = week of (gap_day - 1 business day) and gap_day's week
flag = set()
for g in evd:
    for d in (g, g - pd.offsets.BDay(1)):
        w = wk_of.get(pd.Timestamp(d))
        if w is not None:
            flag.add(str(first[w].date()))
W["event"] = W["week"].isin(flag)
print("event weeks:", int(W["event"].sum()), "of", len(W), "| danger weeks that were event weeks:",
      int(W.loc[W["danger"], "event"].sum()), "of", int(W["danger"].sum()))
print("danger rate: event weeks", round(W.loc[W["event"], "danger"].mean(), 3), "other", round(W.loc[~W["event"], "danger"].mean(), 3))
print(W.loc[W["danger"], ["week", "close_move", "event"]].to_string(index=False))
for name, kw in (("Thu/Fri brake", dict(no_late_down=True)),
                 ("Thu/Fri + event-week brake", dict(no_late_down=True, flagged=flag)),
                 ("event-week brake only", dict(flagged=flag))):
    s = cc3.simulate(h, 0.42, **kw)
    print(name, {k: round(float(v), 4) if isinstance(v, float) else v for k, v in s.items() if k != "assigned_dates"}, s["assigned_dates"])
Path("research_out").mkdir(exist_ok=True); (Path("research_out") / "cc3b.txt").write_text("ok")
