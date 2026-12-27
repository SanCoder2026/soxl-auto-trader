"""CC5 (Dec 27 2026): Santosh asks — sell 2-week calls instead of weekly. Which % above Monday's open keeps the
roll-up rate (an open within 10% of the strike, or expiry above it) at or under ~15% of cycles, and how much more
premium per week than the weekly 35% rule?

Same model as cc2-cc4: Black-Scholes, IV = cc2.IV_MULT x 20-day realized vol, sold at Monday's open.
Rules (same as live): roll UP-and-out when an open >= 90% of the strike, to ~open x (1+pct) without a debit;
roll DOWN (same expiry) to open x (1+pct) for a credit, never Thu/Fri; for 2-week calls roll-downs are also
skipped in the expiry week (gamma risk)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cc2
OUT = Path("research_out"); OUT.mkdir(exist_ok=True)


def simulate(h, pct, H=1, near=0.10, roll_down=True):
    days = list(h.index); wk = h["wk"].to_numpy()
    weeks = sorted(set(wk)); widx = {w: i for i, w in enumerate(weeks)}
    last_of_week = {w: d for d, w in zip(days, wk)}
    st = dict(cycles=0, weeks_covered=0, assigned=0, roll_up=0, roll_down=0, premium=0.0,
              cycles_needing_roll=0, assigned_dates=[])
    pos = None
    T = lambda d, e: (np.busday_count(d.date(), e.date()) + 0.5) / 252
    for i, d in enumerate(days):
        o, c, iv = h.at[d, "Open"], h.at[d, "Close"], h.at[d, "rv"] * cc2.IV_MULT
        w = wk[i]; first = i == 0 or wk[i - 1] != w
        if pos is None and first and widx[w] + H - 1 < len(weeks):
            ew = weeks[widx[w] + H - 1]; K = o * (1 + pct)
            st["premium"] += cc2.call(o, K, T(d, last_of_week[ew]), iv) / o
            st["cycles"] += 1; st["weeks_covered"] += H; pos = dict(K=K, ew=ew, rolled=False)
        elif pos is not None:
            exp_d = last_of_week[pos["ew"]]
            if o >= (1 - near) * pos["K"] and widx[pos["ew"]] + H < len(weeks):
                buy = cc2.call(o, pos["K"], T(d, exp_d), iv)
                ew2 = weeks[widx[pos["ew"]] + H]; T2 = T(d, last_of_week[ew2])
                K2 = o * (1 + pct)
                while K2 > pos["K"] and cc2.call(o, K2, T2, iv) < buy:
                    K2 *= 0.995
                K2 = max(K2, pos["K"])
                st["premium"] += (cc2.call(o, K2, T2, iv) - buy) / o
                st["weeks_covered"] += widx[ew2] - widx[pos["ew"]]
                if not pos["rolled"]:
                    st["cycles_needing_roll"] += 1
                pos = dict(K=K2, ew=ew2, rolled=True); st["roll_up"] += 1
            elif (roll_down and o * (1 + pct) < pos["K"] and d != exp_d and d.weekday() < 3
                  and (H == 1 or wk[i] != pos["ew"])):
                Kd = o * (1 + pct); Te = T(d, exp_d)
                st["premium"] += (cc2.call(o, Kd, Te, iv) - cc2.call(o, pos["K"], Te, iv)) / o
                pos["K"] = Kd; st["roll_down"] += 1
        if pos is not None and d == last_of_week[pos["ew"]]:
            if c > pos["K"]:
                st["assigned"] += 1; st["assigned_dates"].append(f"{d.date()} close {c:.2f} > {pos['K']:.2f}")
                if not pos["rolled"]:
                    st["cycles_needing_roll"] += 1
            pos = None
    st["roll_rate"] = st["cycles_needing_roll"] / max(st["cycles"], 1)
    st["prem_pct_per_week"] = st["premium"] / max(st["weeks_covered"], 1) * 100
    return st


def touch_only(h, pct, H):
    """No rolls at all: fraction of fresh cycles where any later open >= 90% of strike or expiry closes above it,
    and the premium at sale (per week)."""
    days = list(h.index); wk = h["wk"].to_numpy(); weeks = sorted(set(wk))
    first = {}; last = {}
    for d, w in zip(days, wk):
        first.setdefault(w, d); last[w] = d
    hits = n = 0; prem = 0.0
    for j in range(0, len(weeks) - H + 1, H):
        d0, e = first[weeks[j]], last[weeks[j + H - 1]]
        o = h.at[d0, "Open"]; K = o * (1 + pct); iv = h.at[d0, "rv"] * cc2.IV_MULT
        prem += cc2.call(o, K, (np.busday_count(d0.date(), e.date()) + 0.5) / 252, iv) / o
        seg = h.loc[d0:e]
        hit = (seg["Open"].iloc[1:] >= 0.9 * K).any() or seg["Close"].iloc[-1] > K
        hits += hit; n += 1
    return dict(cycles=n, touch_rate=hits / n, prem_pct_per_week=prem / n / H * 100)


h = cc2.load()
res = {}
for since in ("2010", "2020", "2024"):
    hh = h[h.index >= f"{since}-01-01"]
    for H, grid in ((1, (0.25, 0.30, 0.35, 0.40)), (2, (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70))):
        for pct in grid:
            s = simulate(hh, pct, H=H); t = touch_only(hh, pct, H)
            k = f"{since}|{H}wk|{pct:.2f}"
            res[k] = {**{x: s[x] for x in ("cycles", "roll_rate", "roll_up", "roll_down", "assigned", "prem_pct_per_week",
                                           "assigned_dates")},
                      "fresh_touch_rate": t["touch_rate"], "fresh_prem_pct_per_week": t["prem_pct_per_week"]}
            print(f"{k:16s} roll_rate {s['roll_rate']:.1%} touch(no-roll) {t['touch_rate']:.1%} assigned {s['assigned']} "
                  f"rollups {s['roll_up']} prem/wk {s['prem_pct_per_week']:.2f}% (fresh-sale only {t['prem_pct_per_week']:.2f}%)")
(OUT / "cc5_summary.json").write_text(json.dumps(res, indent=1, default=float))
