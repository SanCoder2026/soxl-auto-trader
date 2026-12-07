"""CC3: what did SOXL look like going into its explosive up-weeks, and can a Monday 'rebound-risk' flag
(no rolling down that week) protect Santosh's 42% covered-call routine?

Danger week = SOXL's intraweek high >= +30% above Monday's open, or Friday close >= +25%.
Monday features (known before the open): 20-day vol, VIX (Friday), VIX 5-day change, SOX vs 200-day,
SOXL drawdown from its 60-day high, last week's SOXL return, last 3 weeks' return, chip-earnings/FOMC week.
Then the routine is re-run with: (a) no roll-downs on Thu/Fri, (b) + no roll-downs in flagged weeks.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cc2  # noqa: E402

OUT = Path("research_out"); OUT.mkdir(exist_ok=True)


def weekly_features():
    import yfinance as yf
    h = cc2.load()
    sox = yf.Ticker("^SOX").history(start="2009-01-01")["Close"]; sox.index = sox.index.tz_localize(None)
    vix = yf.Ticker("^VIX").history(start="2009-01-01")["Close"]; vix.index = vix.index.tz_localize(None)
    sox, vix = sox.reindex(h.index).ffill(), vix.reindex(h.index).ffill()
    sma200 = sox.rolling(200).mean()
    hi60 = h["Close"].rolling(60).max()
    rows = []
    for w, g in h.groupby("wk"):
        d0 = g.index[0]
        prev = h[h.index < d0]
        if len(prev) < 70:
            continue
        p = prev.index[-1]
        rows.append(dict(week=str(d0.date()), open=g["Open"].iloc[0],
                         close_move=g["Close"].iloc[-1] / g["Open"].iloc[0] - 1,
                         high_move=g["High"].max() / g["Open"].iloc[0] - 1,
                         rv20=prev["rv"].iloc[-1], vix=vix[p], vix_chg5=vix[p] / vix.loc[:p].iloc[-6] - 1,
                         sox_vs_200=sox[p] / sma200[p] - 1, dd60=prev["Close"].iloc[-1] / hi60[p] - 1,
                         last_wk=prev["Close"].iloc[-1] / prev["Close"].iloc[-6] - 1,
                         last_3wk=prev["Close"].iloc[-1] / prev["Close"].iloc[-16] - 1))
    W = pd.DataFrame(rows).dropna()
    W["danger"] = (W["high_move"] >= 0.30) | (W["close_move"] >= 0.25)
    return h, W


def main():
    h, W = weekly_features()
    pd.set_option("display.width", 220)
    D = W[W["danger"]].copy()
    print(f"{len(W)} weeks, {len(D)} danger weeks ({len(D) / len(W):.1%})")
    print(D[["week", "close_move", "high_move", "rv20", "vix", "vix_chg5", "sox_vs_200", "dd60", "last_wk", "last_3wk"]]
          .round(3).to_string(index=False))
    print("\nmedian, danger vs normal weeks:")
    cols = ["rv20", "vix", "vix_chg5", "sox_vs_200", "dd60", "last_wk", "last_3wk"]
    print(pd.DataFrame({"danger": D[cols].median(), "normal": W[~W["danger"]][cols].median()}).round(3).to_string())

    # candidate Monday flags: catch most danger weeks while flagging few weeks
    flags = {
        "rv20 >= 100%": W["rv20"] >= 1.0,
        "rv20 >= 120%": W["rv20"] >= 1.2,
        "dd60 <= -40%": W["dd60"] <= -0.40,
        "dd60 <= -30%": W["dd60"] <= -0.30,
        "VIX >= 25": W["vix"] >= 25,
        "rv20>=100% or dd60<=-35%": (W["rv20"] >= 1.0) | (W["dd60"] <= -0.35),
        "rv20>=90% & dd60<=-25%": (W["rv20"] >= 0.9) & (W["dd60"] <= -0.25),
        "SOX < 200d & rv20>=80%": (W["sox_vs_200"] < 0) & (W["rv20"] >= 0.8),
    }
    rows = []
    for name, m in flags.items():
        rows.append(dict(flag=name, weeks_flagged=float(m.mean()), danger_caught=float(m[W["danger"]].mean()),
                         danger_rate_if_flagged=float(W.loc[m, "danger"].mean()) if m.any() else 0,
                         danger_rate_if_not=float(W.loc[~m, "danger"].mean())))
    F = pd.DataFrame(rows)
    print("\nflags:\n" + F.round(3).to_string(index=False))

    # routine re-runs at 42%
    best = F.assign(score=F["danger_caught"] - F["weeks_flagged"]).sort_values("score", ascending=False).iloc[0]["flag"]
    flagged_weeks = set(W.loc[flags[best], "week"])
    res = {"danger_weeks": D.round(4).to_dict("records"), "flags": F.round(4).to_dict("records"), "chosen_flag": best}
    for name, kw in (("42% full routine (as before)", {}),
                     ("42% + no roll-down Thu/Fri", dict(no_late_down=True)),
                     (f"42% + no roll-down Thu/Fri + none in flagged weeks [{best}]", dict(no_late_down=True, flagged=flagged_weeks))):
        s = simulate(h, 0.42, **kw)
        res[name] = s
        print(name, {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in s.items() if k != "assigned_dates"},
              s["assigned_dates"])
    (OUT / "cc3_summary.json").write_text(json.dumps(res, indent=1, default=float))


def simulate(h, pct, no_late_down=False, flagged=None, near=0.10):
    """cc2.simulate with two extra brakes on rolling down."""
    days = list(h.index); wk = h["wk"].to_numpy()
    last_of_week = {w: d for d, w in zip(days, wk)}
    first_of = {}
    for d, w in zip(days, wk):
        first_of.setdefault(w, d)
    weeks = sorted(set(wk)); nxt = {w: weeks[i + 1] for i, w in enumerate(weeks[:-1])}
    pos = None
    st = dict(weeks_sold=0, assigned=0, roll_up=0, roll_down=0, skipped_down=0, premium=0.0, assigned_dates=[])
    for i, d in enumerate(days):
        o, c, iv = h.at[d, "Open"], h.at[d, "Close"], h.at[d, "rv"] * cc2.IV_MULT
        w = wk[i]; first = i == 0 or wk[i - 1] != w
        if pos is None and first:
            K = o * (1 + pct); T = (np.busday_count(d.date(), last_of_week[w].date()) + 0.5) / 252
            st["premium"] += cc2.call(o, K, T, iv) / o; st["weeks_sold"] += 1; pos = dict(K=K, w=w)
        elif pos is not None:
            exp_d = last_of_week[pos["w"]]; T_old = (np.busday_count(d.date(), exp_d.date()) + 0.5) / 252
            if o >= (1 - near) * pos["K"] and pos["w"] in nxt:
                buy = cc2.call(o, pos["K"], T_old, iv); w2 = nxt[pos["w"]]
                T2 = (np.busday_count(d.date(), last_of_week[w2].date()) + 0.5) / 252
                K2 = o * (1 + pct)
                while K2 > pos["K"] and cc2.call(o, K2, T2, iv) < buy:
                    K2 *= 0.995
                K2 = max(K2, pos["K"])
                st["premium"] += (cc2.call(o, K2, T2, iv) - buy) / o; pos = dict(K=K2, w=w2); st["roll_up"] += 1
            elif o * (1 + pct) < pos["K"] and d != exp_d:
                wk_start = str(first_of[w].date())
                if (no_late_down and d.weekday() >= 3) or (flagged and wk_start in flagged):
                    st["skipped_down"] += 1
                else:
                    Kd = o * (1 + pct)
                    st["premium"] += (cc2.call(o, Kd, T_old, iv) - cc2.call(o, pos["K"], T_old, iv)) / o
                    pos["K"] = Kd; st["roll_down"] += 1
        if pos is not None and d == last_of_week[pos["w"]]:
            if c > pos["K"]:
                st["assigned"] += 1; st["assigned_dates"].append(f"{d.date()} close {c:.2f} > {pos['K']:.2f}")
            pos = None
    st["prem_pct_wk"] = st["premium"] / max(st["weeks_sold"], 1) * 100
    return st


if __name__ == "__main__":
    main()
