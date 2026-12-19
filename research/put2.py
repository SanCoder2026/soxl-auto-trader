"""PUT2: honest P&L for weekly short SOXL puts. put1 showed 'no-debit' roll-down-and-out is impossible in crashes
(the strike gets stuck and losses hide). Here every week settles: sell Monday at open x (1-pct); variants
  A) hold to Friday: if close < K you are assigned (loss = K - close, marked at Friday close)
  B) defend: if any day's open <= K x (1+near), buy back (realised debit) and resell next week at open x (1-pct)
Net = premium - losses, per $ of cash collateral (strike), per week. Also the worst week and worst 3-month stretch."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import cc2
from put1 import put
OUT = Path("research_out")


def run(h, pct, defend=False, near=0.10, skew=1.1):
    days = list(h.index); wk = h["wk"].to_numpy()
    last = {w: d for d, w in zip(days, wk)}
    weeks = sorted(set(wk)); nxt = {w: weeks[i + 1] for i, w in enumerate(weeks[:-1])}
    pos = None; pnl = []; asg = 0; defends = 0; ev = []
    for i, d in enumerate(days):
        o, c = h.at[d, "Open"], h.at[d, "Close"]; iv = h.at[d, "rv"] * cc2.IV_MULT * skew
        w = wk[i]; first = i == 0 or wk[i - 1] != w
        if pos is None and first:
            K = o * (1 - pct); T = (np.busday_count(d.date(), last[w].date()) + 0.5) / 252
            pos = dict(K=K, w=w, prem=put(o, K, T, iv), d=d)
        elif pos is not None and defend and o <= (1 + near) * pos["K"] and d != last[pos["w"]] and pos["w"] in nxt:
            T_old = (np.busday_count(d.date(), last[pos["w"]].date()) + 0.5) / 252
            buy = put(o, pos["K"], T_old, iv); w2 = nxt[pos["w"]]
            pnl.append((d, (pos["prem"] - buy) / pos["K"])); defends += 1
            K2 = o * (1 - pct); T2 = (np.busday_count(d.date(), last[w2].date()) + 0.5) / 252
            pos = dict(K=K2, w=w2, prem=put(o, K2, T2, iv), d=d)
        if pos is not None and d == last[pos["w"]]:
            loss = max(0.0, pos["K"] - c)
            if loss > 0:
                asg += 1; ev.append(f"{d.date()} {(c / pos['K'] - 1) * 100:.1f}%")
            pnl.append((d, (pos["prem"] - loss) / pos["K"])); pos = None
    s = pd.Series([x for _, x in pnl], index=[d for d, _ in pnl])
    q = s.groupby(s.index.to_period("Q")).sum()
    return dict(weeks=len(s), assigned=asg, defends=defends, net_pct_wk=round(s.mean() * 100, 3),
                win_weeks=round((s > 0).mean() * 100, 1), worst_week=round(s.min() * 100, 1),
                worst_quarter=round(q.min() * 100, 1), total_pct=round(s.sum() * 100, 1), worst_events=sorted(ev, key=lambda e: float(e.split()[1][:-1]))[:4])


h = cc2.load()
res = {}
for since in ("2010", "2020"):
    hh = h[h.index >= f"{since}-01-01"]
    for pct in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for defend in (False, True):
            k = f"{since}|{pct:.2f}|{'defend' if defend else 'hold'}"
            res[k] = run(hh, pct, defend); print(k, res[k])
(OUT / "put2_summary.json").write_text(json.dumps(res, indent=1, default=float))
