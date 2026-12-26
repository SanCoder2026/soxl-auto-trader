"""Strategy tournament — the bot's self-learning core (v2, daily).

Research (research/lab*.py, walk-forward 2000–2026) showed:
  * hourly SOXL/SOXS timing: no edge; picking the single best strategy each year: chases noise
  * equal-weight of the TOP-3 strategy families (each family's most robust config) re-selected
    YEARLY was the best rule in both 2000–26 (+12.7%/yr) and 2013–26 (+17.1%/yr) walk-forward tests
  * SOXL overnight (close→open) earns the return; intraday (open→close) loses it
Nightly: every config of every family is re-scored on all data since 2010 (plateau-smoothed), the
leaderboard and family champions are updated, Claude-proposed candidates compete too.
Capital moves to new picks only on the first run of a new year (tested cadence) or if no picks exist.
"""
from __future__ import annotations

import sys
from datetime import date

import numpy as np
import pandas as pd

from .core import REPORTS, ROOT, STATE, load_config, log_learning, now_et, read_json, write_json

sys.path.insert(0, str(ROOT / "research"))
import lab  # noqa: E402
import lab2  # noqa: E402
import volume  # noqa: E402

# Library = price families + overnight + volume-confirmed breakout (lab6: only volume idea that added value;
# lag=1 = uses yesterday's completed volume, because the 15:45 decision can't see today's full volume).
# MACD, OBV, CMF, A/D, MFI were tested (lab5) and showed no edge -> not in the live library.
ALL_FAMILIES = {**lab.FAMILIES, "overnight": (lab2.s_overnight, lab2.OVERNIGHT),
                "vol_breakout": (volume.s_vol_breakout, {**volume.VOLUME_FAMILIES["vol_breakout"][1], "lag": [1]})}
TRAIN_START = "2010-03-12"


def s_season(f, a, b, trend=0):
    """Calendar window (research month2, Dec 12 2026): long SOXL from month a through month b (wraps the year).
    Oct/Nov->Feb was the only window picked on SOX 1994-2009 that held up on 2010-2026 (SOXL Oct->Feb up 14/16 yrs)
    but every window lagged buy-and-hold and kept -57..-83% drops. trend=200 also requires SOX above its 200-day avg."""
    idx = f["c"].index
    nxt = (idx + pd.offsets.BDay(1)).month  # position set at close t earns day t+1 -> use t+1's month
    inw = (nxt >= a) & (nxt <= b) if a <= b else (nxt >= a) | (nxt <= b)
    pos = pd.Series(np.where(inw, 1.0, 0.0), index=idx)
    if trend:
        pos = pos.where(f["c"] > f[f"sma{trend}"], 0.0)
    return pos


# Shadow-only: scored and tracked live every day, but never eligible for real capital until Santosh's review.
SHADOW_ONLY = {"season": (s_season, {"a": [9, 10, 11], "b": [12, 2, 5], "trend": [0, 200]})}


def load_market(df: pd.DataFrame | None = None):
    df = lab.load() if df is None else df
    R = lab.build_returns(df)
    f = lab.feats(df)
    try:
        f = volume.add_feats({k: v.reindex(R.index) for k, v in f.items()}, volume.load_soxx(), R.index)
    except Exception as e:  # volume data unavailable: volume strategies sit in cash
        print(f"[tournament] SOXX volume unavailable: {e}")
        f = {k: v.reindex(R.index) for k, v in f.items()}
        f["has_vol"] = pd.Series(False, index=R.index)
        for k_ in ("hi20", "hi50", "vratio20"):
            f[k_] = pd.Series(np.nan, index=R.index)
    R = R[R.index >= TRAIN_START]
    f = {k: v.reindex(R.index) for k, v in f.items()}
    return df, R, f


def positions(fam: str, cfg: dict, f) -> pd.Series:
    fn = {**ALL_FAMILIES, **SHADOW_ONLY}[fam][0]
    return fn(f, **cfg).reindex(f["c"].index).fillna(0)


def returns(fam: str, pos: pd.Series, R) -> pd.Series:
    return (lab2.run_overnight(pos, R) if fam == "overnight" else lab.run(pos, R)).fillna(0)


def parse_key(k: str):
    fam, rest = k.split("|", 1)
    cfg = {}
    for kv in rest.split(","):
        a, b = kv.split("=")
        try:
            cfg[a] = float(b) if "." in b else int(b)
        except ValueError:
            cfg[a] = b
    return fam, cfg


def build_cache(f, R, extra: list | None = None):
    cache = {}
    for fam, (fn, params) in ALL_FAMILIES.items():
        for cfg in lab.grid(params):
            k = lab.key(fam, cfg)
            cache[k] = {"fam": fam, "ret": returns(fam, positions(fam, cfg, f), R), "neighbors": lab.neighbors(fam, cfg, params)}
    for fam, (fn, params) in SHADOW_ONLY.items():
        for cfg in lab.grid(params):
            k = lab.key(fam, cfg)
            cache[k] = {"fam": fam, "ret": returns(fam, positions(fam, cfg, f), R),
                        "neighbors": lab.neighbors(fam, cfg, params), "shadow_only": True}
    for c in extra or []:  # Claude/LLM-proposed candidates: same families, new parameter values
        try:
            fam, cfg = c["family"], c["params"]
            k = lab.key(fam, cfg) + "|proposed"
            cache[k] = {"fam": fam, "ret": returns(fam, positions(fam, cfg, f), R), "neighbors": [], "proposed": True}
        except Exception as e:
            print(f"[tournament] bad candidate {c}: {e}")
    return cache


def score_all(cache) -> dict:
    raw = {k: lab.objective(v["ret"]) for k, v in cache.items()}
    out = {}
    for k, v in cache.items():
        nb = [raw[j] for j in v["neighbors"] if j in raw]
        out[k] = 0.5 * raw[k] + 0.5 * float(np.mean(nb)) if nb else raw[k] - 0.1  # un-neighboured = small penalty
    return out


def select(cache, scores, k=3) -> list[str]:
    cache = {k: v for k, v in cache.items() if not v.get("shadow_only")}  # shadow-only families never get capital
    fams = sorted({v["fam"] for v in cache.values()})
    champ = {fm: max((x for x in cache if cache[x]["fam"] == fm), key=scores.get) for fm in fams}
    return sorted(champ.values(), key=scores.get, reverse=True)[:k], champ


def load_brain() -> dict:
    return read_json("brain_v2.json", {}) or {}


def target_from(chosen: list[str], f) -> dict:
    """Latest target split into a daily (close→close) part and an overnight-only part, as fraction of equity.
    +1 = 100% SOXL, -1 = 100% SOXS."""
    w = 1.0 / max(len(chosen), 1)
    daily = overnight = 0.0
    parts = {}
    for k in chosen:
        fam, cfg = parse_key(k.replace("|proposed", ""))
        p = float(positions(fam, cfg, f).iloc[-1])
        parts[k] = round(p, 3)
        if fam == "overnight":
            overnight += w * p
        else:
            daily += w * p
    return {"daily": round(daily, 4), "overnight": round(overnight, 4), "parts": parts}


def run_tournament(df: pd.DataFrame | None = None, force_reselect: bool = False) -> dict:
    cfg = load_config()
    T = cfg.get("tournament", {})
    k = int(T.get("top_k", 3))
    brain = load_brain()
    df, R, f = load_market(df)
    prev_thru = brain.get("data_through")
    if prev_thru and str(R.index[-1].date()) < prev_thru:  # stale download (e.g. a retry run hit an old cache): change nothing
        print(f"[tournament] data through {R.index[-1].date()} is older than last run's {prev_thru}; skipping")
        return brain
    cache = build_cache(f, R, brain.get("candidates", []))
    scores = score_all(cache)
    chosen_now, champ = select(cache, scores, k)

    today = now_et().date()
    last_sel = brain.get("selected_on")
    reselect = force_reselect or not brain.get("chosen") or (last_sel and date.fromisoformat(last_sel).year < today.year)
    if not brain.get("v1_retired_logged"):
        log_learning("engine", "v1 hourly engine retired (10-year test: no edge). Entries before this line are from v1 and "
                     "no longer affect trading. v2 = daily strategy tournament.", {})
        brain["v1_retired_logged"] = True
    if reselect:
        old = brain.get("chosen", [])
        brain["chosen"], brain["selected_on"] = chosen_now, today.isoformat()
        log_learning("tournament_select", f"Capital re-allocated to top-{k} strategy families: {', '.join(chosen_now)}",
                     {"previous": old, "scores": {c: round(scores[c], 3) for c in chosen_now}})
    elif chosen_now != brain["chosen"]:
        brain.setdefault("watch", [])
        msg = f"Leaderboard now prefers {chosen_now}; holding yearly picks {brain['chosen']} until {today.year + 1}-01 (tested cadence)"
        if brain.get("last_watch_msg") != msg:
            log_learning("tournament_watch", msg, {"scores": {c: round(scores[c], 3) for c in set(chosen_now) | set(brain["chosen"])}})
            brain["last_watch_msg"] = msg

    # leaderboard + family champions with recent performance
    def recent(r, days):
        return lab.stats(r.iloc[-days:])
    board = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:20]
    brain["leaderboard"] = [{"cfg": c, "score": round(s, 3), "cagr_since_2010": round(lab.stats(cache[c]["ret"])["cagr"], 4),
                             "maxdd": round(lab.stats(cache[c]["ret"])["maxdd"], 4),
                             "last_1y": round(recent(cache[c]["ret"], 252)["cagr"], 4)} for c, s in board]
    brain["families"] = {fm: {"champion": c, "score": round(scores[c], 3), "last_1y": round(recent(cache[c]["ret"], 252)["cagr"], 4)}
                         for fm, c in champ.items()}
    port = pd.concat([cache[c]["ret"] for c in brain["chosen"] if c in cache], axis=1).mean(axis=1)
    brain["portfolio_stats_since_2010_IN_SAMPLE"] = lab.stats(port)
    brain["target"] = target_from(brain["chosen"], f)
    brain["market"] = {"sox": round(float(f["c"].iloc[-1]), 2), "sma200": round(float(f["sma200"].iloc[-1]), 2),
                       "sox_vs_sma200": round(float(f["c"].iloc[-1] / f["sma200"].iloc[-1] - 1), 4),
                       "sma20_vs_sma200": round(float(f["sma20"].iloc[-1] / f["sma200"].iloc[-1] - 1), 4),
                       "vol20": round(float(f["vol20"].iloc[-1]), 3), "vol20_pct": round(float(f["vol20_pct"].iloc[-1]), 3),
                       "vix": round(float(f["vix"].iloc[-1]), 2), "date": str(f["c"].index[-1].date())}
    brain["shadow"] = shadow_league(cache, brain, port, scores)
    brain["n_configs"] = len(cache)
    brain["last_learn"] = now_et().isoformat(timespec="seconds")
    brain["data_through"] = str(R.index[-1].date())
    brain["candidates"] = [c for c in brain.get("candidates", []) if lab.key(c["family"], c["params"]) + "|proposed" in
                           [b["cfg"] for b in brain["leaderboard"]]][:5]  # keep proposals only if they made the board
    write_json("brain_v2.json", brain)
    eq = pd.DataFrame({"portfolio": (1 + port).cumprod(), "soxl_buy_hold": (1 + R["r_bull"]).cumprod()})
    eq.resample("ME").last().to_csv(STATE / "tournament_equity_monthly.csv")
    _report(brain)
    return brain


SHADOW_START = "2026-11-30"  # paper trading start: every config is "traded" in shadow from here, on live data


def shadow_league(cache, brain, port, scores) -> dict:
    """Daily evolution without overfitting: every config in the library (plus Claude's proposals) runs in shadow on
    live data since paper trading began. Nothing changes the money until the yearly re-selection, but the record
    of what would have worked accumulates every day and is logged."""
    start = pd.Timestamp(SHADOW_START)
    fwd = {c: float((1 + v["ret"][v["ret"].index >= start]).prod() - 1) for c, v in cache.items()}
    live = float((1 + port[port.index >= start]).prod() - 1)
    ranked = sorted(fwd.items(), key=lambda x: x[1], reverse=True)
    beat = sum(1 for _, r in ranked if r > live + 1e-9)
    by_fam = {}
    for c, r in ranked:
        by_fam.setdefault(cache[c]["fam"], (c, r))
    days = int((port.index >= start).sum())
    out = {"since": SHADOW_START, "days": days, "live_blend": round(live, 4), "configs": len(fwd),
           "beating_live": beat, "top5": [{"cfg": c, "ret": round(r, 4)} for c, r in ranked[:5]],
           "best_by_family": {f: {"cfg": c, "ret": round(r, 4)} for f, (c, r) in by_fam.items()},
           "proposals": {c: round(r, 4) for c, r in fwd.items() if c.endswith("|proposed")}}
    prev = brain.get("shadow", {})
    if days and prev.get("days") != days:
        log_learning("shadow", f"Day {days} of live shadow test: live blend {live:+.1%}; {beat}/{len(fwd)} configs did better; "
                     f"best {ranked[0][0]} {ranked[0][1]:+.1%}; best per family: "
                     + ", ".join(f"{f} {r:+.1%}" for f, (c, r) in sorted(by_fam.items(), key=lambda x: -x[1][1])[:4]),
                     {"top5": out["top5"]})
    return out


def _report(b):
    d = now_et().date().isoformat()
    L = [f"# Tournament report — {d}", "", f"Data through {b['data_through']} · {b['n_configs']} strategy configs competing", "",
         f"**Capital allocated (since {b['selected_on']}, re-selected yearly):**"]
    L += [f"- {c}" for c in b["chosen"]]
    t = b["target"]
    L += ["", f"Target now: daily {t['daily']:+.0%} · overnight-only {t['overnight']:+.0%} (+ = SOXL, − = SOXS)", "",
          "## Family champions (score · last 12 months)"]
    L += [f"- {fm}: `{v['champion']}` · {v['score']:.2f} · {v['last_1y']:+.1%}" for fm, v in sorted(b["families"].items(), key=lambda x: -x[1]["score"])]
    (REPORTS / f"tournament_{d}.md").write_text("\n".join(L) + "\n")
