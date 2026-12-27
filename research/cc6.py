"""CC6 (Dec 27 2026): Santosh's idea — pick the weekly strike % from LAST week's direction:
after an UP week a closer strike (~20%) is enough; after a DOWN week go further out (~40%) to survive a snap-back.
Part A: for weeks after up / down (and big up / big down) weeks, how often a fresh weekly call needs a roll-up
(any later open >= 90% of strike, or Friday close above it) and the premium at sale, per strike %.
Part B: the full live routine (roll-up 10% trigger, no-debit; roll-downs Mon-Wed only) with the % chosen each
week from last week's move, vs fixed 30% / 35%. Same Black-Scholes model as cc2-cc5."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import cc2
OUT = Path("research_out"); OUT.mkdir(exist_ok=True)

h = cc2.load()
print("last rows:\n" + h[["Open", "High", "Low", "Close"]].tail(8).round(2).to_string())
bad = h[(h["Open"] / h["Close"].shift(1) - 1).abs() > 0.35]
print("suspicious opens (>35% gap):\n" + bad[["Open", "Close"]].tail(10).round(2).to_string())
days = list(h.index); wk = h["wk"].to_numpy(); weeks = sorted(set(wk))
first, last = {}, {}
for d, w in zip(days, wk):
    first.setdefault(w, d); last[w] = d
prev_ret = {}
for i, w in enumerate(weeks[1:], 1):
    p = weeks[i - 1]
    prev_ret[w] = h.at[last[p], "Close"] / h.at[first[p], "Open"] - 1
T = lambda d, e: (np.busday_count(d.date(), e.date()) + 0.5) / 252


def cls(r):
    return "up" if r > 0 else "down"


def cls4(r):
    return "big up (>+10%)" if r > 0.10 else "up (0..+10%)" if r > 0 else "down (0..-10%)" if r > -0.10 else "big down (<-10%)"


def part_a(since):
    rows = []
    for w in weeks:
        if w not in prev_ret or first[w] < pd.Timestamp(f"{since}-01-01"):
            continue
        d0, e = first[w], last[w]; o = h.at[d0, "Open"]; iv = h.at[d0, "rv"] * cc2.IV_MULT; seg = h.loc[d0:e]
        for pct in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            K = o * (1 + pct)
            hit = bool((seg["Open"].iloc[1:] >= 0.9 * K).any() or seg["Close"].iloc[-1] > K)
            rows.append(dict(cls=cls(prev_ret[w]), cls4=cls4(prev_ret[w]), pct=pct, hit=hit,
                             prem=cc2.call(o, K, T(d0, e), iv) / o * 100,
                             high_move=seg["High"].max() / o - 1))
    return pd.DataFrame(rows)


def simulate(hh, pct_for, near=0.10):
    dd = list(hh.index); wkk = hh["wk"].to_numpy(); ws = sorted(set(wkk)); wi = {w: i for i, w in enumerate(ws)}
    st = dict(weeks_sold=0, weeks_covered=0, assigned=0, roll_up=0, roll_down=0, premium=0.0, rolled_weeks=0, assigned_dates=[])
    pos = None
    for i, d in enumerate(dd):
        o, c, iv = hh.at[d, "Open"], hh.at[d, "Close"], hh.at[d, "rv"] * cc2.IV_MULT
        w = wkk[i]; isfirst = i == 0 or wkk[i - 1] != w; pct = pct_for(w)
        if pos is None and isfirst:
            K = o * (1 + pct); st["premium"] += cc2.call(o, K, T(d, last[w]), iv) / o
            st["weeks_sold"] += 1; st["weeks_covered"] += 1; pos = dict(K=K, w=w, rolled=False)
        elif pos is not None:
            exp_d = last[pos["w"]]
            if o >= (1 - near) * pos["K"] and wi[pos["w"]] + 1 < len(ws):
                buy = cc2.call(o, pos["K"], T(d, exp_d), iv); w2 = ws[wi[pos["w"]] + 1]; T2 = T(d, last[w2])
                K2 = o * (1 + pct)
                while K2 > pos["K"] and cc2.call(o, K2, T2, iv) < buy:
                    K2 *= 0.995
                K2 = max(K2, pos["K"])
                st["premium"] += (cc2.call(o, K2, T2, iv) - buy) / o; st["weeks_covered"] += 1
                if not pos["rolled"]:
                    st["rolled_weeks"] += 1
                pos = dict(K=K2, w=w2, rolled=True); st["roll_up"] += 1
            elif o * (1 + pct) < pos["K"] and d != exp_d and d.weekday() < 3:
                Kd = o * (1 + pct); Te = T(d, exp_d)
                st["premium"] += (cc2.call(o, Kd, Te, iv) - cc2.call(o, pos["K"], Te, iv)) / o
                pos["K"] = Kd; st["roll_down"] += 1
        if pos is not None and d == last[pos["w"]]:
            if c > pos["K"]:
                st["assigned"] += 1; st["assigned_dates"].append(f"{d.date()} close {c:.2f} > {pos['K']:.2f}")
            pos = None
    st["roll_rate"] = st["rolled_weeks"] / max(st["weeks_sold"], 1)
    st["prem_pct_per_week"] = st["premium"] / max(st["weeks_covered"], 1) * 100
    return st


res = {"part_a": {}, "part_b": {}}
pd.set_option("display.width", 200)
for since in ("2010", "2020", "2024"):
    A = part_a(since)
    for col in ("cls", "cls4"):
        t = A.groupby([col, "pct"]).agg(n=("hit", "size"), roll_rate=("hit", "mean"), prem=("prem", "mean")).reset_index()
        print(f"\n== {since}+ by {col}: roll-up rate / premium % at sale\n" +
              t.pivot(index="pct", columns=col, values="roll_rate").round(3).to_string() + "\n" +
              t.pivot(index="pct", columns=col, values="prem").round(2).to_string() + "\nweeks: " +
              str(t.groupby(col)["n"].first().to_dict()))
        res["part_a"][f"{since}|{col}"] = t.round(4).to_dict("records")
    hh = h[h.index >= f"{since}-01-01"]
    strategies = {"fixed 30%": (0.30, 0.30), "fixed 35%": (0.35, 0.35), "up 20 / down 40": (0.20, 0.40),
                  "up 25 / down 40": (0.25, 0.40), "up 25 / down 35": (0.25, 0.35), "up 30 / down 40": (0.30, 0.40),
                  "up 20 / down 35": (0.20, 0.35)}
    print(f"\n== {since}+ full routine")
    fns = {n: (lambda w, pu=pu, pdn=pdn: pu if prev_ret.get(w, 0) > 0 else pdn) for n, (pu, pdn) in strategies.items()}
    fns["30, but 40 after big down (<-10%)"] = lambda w: 0.40 if prev_ret.get(w, 0) < -0.10 else 0.30
    fns["25 up / 30 small down / 40 big down"] = lambda w: 0.40 if prev_ret.get(w, 0) < -0.10 else 0.25 if prev_ret.get(w, 0) > 0 else 0.30
    fns["SANTOSH: 25 big up / 30 / 35 big down"] = lambda w: 0.25 if prev_ret.get(w, 0) > 0.10 else 0.35 if prev_ret.get(w, 0) < -0.10 else 0.30
    fns["30, but 45 after big down"] = lambda w: 0.45 if prev_ret.get(w, 0) < -0.10 else 0.30
    for name, fn in fns.items():
        s = simulate(hh, fn)
        res["part_b"][f"{since}|{name}"] = s
        lastK = s.get("open_K")
        print(f"{name:36s} roll-up weeks {s['roll_rate']:.1%} rollups {s['roll_up']} rolldowns {s['roll_down']} "
              f"assigned {s['assigned']} prem/wk {s['prem_pct_per_week']:.3f}%  {s['assigned_dates'][-3:]}")
(OUT / "cc6_summary.json").write_text(json.dumps(res, indent=1, default=float))
