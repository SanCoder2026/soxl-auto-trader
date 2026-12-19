"""PUT1 (Dec 19 2026): weekly short PUTS on SOXL, the mirror of Santosh's call routine.
Monday: sell a put at Monday open x (1 - pct). If SOXL rises midweek (Mon-Wed), roll UP same expiry to open x (1-pct)
for a credit. If any day's open is within `near` of the strike (open <= strike x (1+near)), roll DOWN-AND-OUT to next
week at ~open x (1-pct), no debit (strike raised toward the old one until the roll pays). Assigned if Friday close < K.
Premium model: Black-Scholes with IV = 0.92 x 20d realised vol (cc1 calibration) x skew (puts usually trade richer).
Reports assignments, premium/week, and the loss on assignment weeks (vs. the strike)."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cc2
OUT = Path("research_out"); OUT.mkdir(exist_ok=True)


def put(S, K, T, iv):
    return cc2.call(S, K, T, iv) - S + K * math.exp(-cc2.R * T) if T > 1e-6 else max(0.0, K - S)


def simulate(h, pct, near=0.10, skew=1.0, roll_up=True):
    days = list(h.index); wk = h["wk"].to_numpy()
    last = {w: d for d, w in zip(days, wk)}
    weeks = sorted(set(wk)); nxt = {w: weeks[i + 1] for i, w in enumerate(weeks[:-1])}
    pos = None
    st = dict(weeks_sold=0, assigned=0, roll_down=0, roll_up=0, premium=0.0, losses=[], dates=[])
    for i, d in enumerate(days):
        o, c = h.at[d, "Open"], h.at[d, "Close"]; iv = h.at[d, "rv"] * cc2.IV_MULT * skew
        w = wk[i]; first = i == 0 or wk[i - 1] != w
        if pos is None and first:
            K = o * (1 - pct); T = (np.busday_count(d.date(), last[w].date()) + 0.5) / 252
            st["premium"] += put(o, K, T, iv) / o; st["weeks_sold"] += 1; pos = dict(K=K, w=w)
        elif pos is not None:
            T_old = (np.busday_count(d.date(), last[pos["w"]].date()) + 0.5) / 252
            if o <= (1 + near) * pos["K"] and pos["w"] in nxt:          # danger: roll down and out
                buy = put(o, pos["K"], T_old, iv); w2 = nxt[pos["w"]]
                T2 = (np.busday_count(d.date(), last[w2].date()) + 0.5) / 252
                K2 = o * (1 - pct)
                while K2 < pos["K"] and put(o, K2, T2, iv) < buy:
                    K2 *= 1.005
                K2 = min(K2, pos["K"])
                st["premium"] += (put(o, K2, T2, iv) - buy) / o; pos = dict(K=K2, w=w2); st["roll_down"] += 1
            elif roll_up and o * (1 - pct) > pos["K"] and d.weekday() <= 2 and d != last[pos["w"]]:
                Ku = o * (1 - pct)
                st["premium"] += (put(o, Ku, T_old, iv) - put(o, pos["K"], T_old, iv)) / o
                pos["K"] = Ku; st["roll_up"] += 1
        if pos is not None and d == last[pos["w"]]:
            if c < pos["K"]:
                st["assigned"] += 1; st["losses"].append(round((c / pos["K"] - 1) * 100, 1))
                st["dates"].append(f"{d.date()} close {c:.2f} < {pos['K']:.2f}")
            pos = None
    st["prem_pct_wk"] = round(st["premium"] / max(st["weeks_sold"], 1) * 100, 3)
    st["worst_loss"] = min(st["losses"]) if st["losses"] else 0
    return st


h = cc2.load()
res = {}
for since in ("2010", "2020", "2024"):
    hh = h[h.index >= f"{since}-01-01"]
    for pct in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        for skew in (1.0, 1.2):
            s = simulate(hh, pct, skew=skew)
            k = f"{since}|{pct:.2f}|skew{skew}"
            res[k] = {x: s[x] for x in ("weeks_sold", "assigned", "roll_down", "roll_up", "prem_pct_wk", "worst_loss", "losses", "dates")}
            print(k, s["weeks_sold"], "asg", s["assigned"], "dn", s["roll_down"], "prem%", s["prem_pct_wk"], "worst", s["worst_loss"], s["dates"][-3:])
# no-roll variant for comparison (shows what rolling buys)
for pct in (0.25, 0.30, 0.35):
    s = simulate(h, pct, near=-1)
    res[f"2010|{pct:.2f}|noroll"] = {x: s[x] for x in ("weeks_sold", "assigned", "prem_pct_wk", "worst_loss", "losses")}
    print("noroll", pct, s["assigned"], s["prem_pct_wk"], s["worst_loss"])
(OUT / "put1_summary.json").write_text(json.dumps(res, indent=1, default=float))
