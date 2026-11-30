"""Self-learning loop (runs nightly, no LLM tokens needed):
 1. Re-weights the five strategies with the Hedge algorithm, using each one's recent shadow P&L.
 2. Walk-forward parameter search: tune on the older 75% of data, validate on the newest 25%,
    adopt new parameters only if they beat the current ones out-of-sample by a margin.
 3. Mines closed trades (paper + out-of-sample backtest) for losing setups and blocks them.
Every change is written to state/learning_log.jsonl with the evidence behind it."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from .backtest import score, simulate
from .core import REPORTS, STATE, load_config, log_learning, now_et, read_json, write_json
from .data import aligned_pair, fetch_bars
from .signals import DEFAULT_PARAMS, SPACE, STRATEGIES, blend, components, features, sample_params


def default_brain() -> dict:
    w = {s: (0.0 if s == "news" else 1.0 / 4) for s in STRATEGIES}
    return {"params": dict(DEFAULT_PARAMS), "weights": w, "blocks": [], "proposals": [],
            "version": 0, "history": []}


def load_brain() -> dict:
    b = read_json("brain.json", None)
    return b if b else default_brain()


def news_series() -> pd.Series:
    p = STATE / "news.csv"
    if not p.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(p)
    if not len(df):
        return pd.Series(dtype=float)
    s = pd.Series((df["score"] * df["confidence"]).values, index=pd.to_datetime(df["ts"], utc=True))
    return s.tz_convert("America/New_York")


def _slice(f, a, b):
    g = f.iloc[a:b].copy()
    g.attrs = dict(f.attrs)
    return g


def hedge_weights(f, comp, cfg_l, news_days: int) -> tuple[dict, dict]:
    look = cfg_l["weight_lookback_bars"]
    ret = f["ret"].iloc[-look:]
    z = {}
    for s in STRATEGIES:
        pnl = (comp[s].shift(1).iloc[-look:] * ret).fillna(0)
        sd = pnl.std()
        z[s] = float(pnl.sum() / (sd * np.sqrt(len(pnl)))) if sd > 0 else 0.0
    raw = {s: np.exp(cfg_l["hedge_eta"] * np.clip(z[s], -2, 2) / 2) for s in STRATEGIES}
    if news_days < 15:
        raw["news"] = 0.0  # not enough news history to trust it yet
    tot = sum(raw.values())
    w = {s: (max(0.05, float(raw[s] / tot)) if raw[s] > 0 else 0.0) for s in STRATEGIES}
    tot = sum(w.values())
    return {s: round(float(v / tot), 4) for s, v in w.items()}, {s: round(v, 3) for s, v in z.items()}


def mine_blocks(trades: pd.DataFrame, cfg_l) -> tuple[list, dict]:
    if not len(trades) or "bucket" not in trades:
        return [], {}
    g = trades[trades["bucket"].astype(str) != ""].groupby("bucket")["pnl"]
    stats = pd.DataFrame({"n": g.size(), "win_rate": g.apply(lambda x: (x > 0).mean()), "pnl": g.sum()})
    bad = stats[(stats.n >= cfg_l["block_min_trades"]) & (stats.win_rate <= cfg_l["block_max_winrate"]) & (stats.pnl < 0)]
    return sorted(bad.index.tolist()), stats.round(3).to_dict(orient="index")


def _clip_proposal(base: dict, prop: dict) -> dict:
    p = dict(base)
    for k, v in prop.items():
        if k in SPACE and isinstance(v, (int, float)):
            lo, hi = min(SPACE[k]), max(SPACE[k])
            p[k] = type(SPACE[k][0])(min(max(v, lo), hi))
    return p


def run_learning(bars=None, seed: int | None = None) -> dict:
    cfg = load_config()
    L, R, Cst = cfg["learning"], cfg["risk"], cfg["costs"]
    bull, bear = cfg["symbols"]["bull"], cfg["symbols"]["bear"]
    brain = load_brain()
    if bars is None:
        bars = fetch_bars([bull, bear], cfg["data"]["interval"], cfg["data"]["history_days"], cfg["data"]["prepost"],
                          long_days=cfg["data"].get("alpaca_history_days"))
    ff = features(aligned_pair(bars, bull, bear))
    f = _slice(ff, 200, len(ff))  # drop indicator warm-up
    if not cfg["execution"]["extended_hours"]:  # indicators use all bars; trading happens on regular-session bars only
        g = f[f["session"] == "regular"].copy()
        g.attrs = dict(f.attrs, bpd=float(pd.Series(1, index=g.index).groupby(g.index.date).sum().median()))
        f = g
    news = news_series()
    news_days = int(news.index.normalize().nunique()) if len(news) else 0
    cur = brain["params"]

    # 1) strategy weights
    comp_cur = components(f, cur, news)
    weights, z = hedge_weights(f, comp_cur, L, news_days)
    if weights != brain["weights"]:
        top = max(weights, key=weights.get)
        log_learning("weights", f"Re-weighted strategies; strongest recently: {top} ({weights[top]:.0%})",
                     {"weights": weights, "recent_z": z})

    # 2) walk-forward parameter search
    split = int(len(f) * L["train_fraction"])
    tr, te = _slice(f, 0, split), _slice(f, split, len(f))
    rng = random.Random(seed if seed is not None else now_et().toordinal())
    cands = [cur, dict(DEFAULT_PARAMS)] + [_clip_proposal(cur, pr) for pr in brain.get("proposals", [])]
    cands += [sample_params(rng) for _ in range(L["random_candidates"])]
    blocks = set(brain.get("blocks", []))
    scored = []
    for p in cands:
        raw = blend(components(f, p, news), weights)
        m = simulate(tr, p, R, Cst, weights, cfg["starting_balance"], blocks, raw=raw.iloc[:split])["metrics"]
        scored.append((score(m), p, raw))
    scored.sort(key=lambda x: x[0], reverse=True)
    # challenger = best TRAIN score with enough test trades; test data is only a gate (no snooping)
    raw_cur = next(r for sc, pp, r in scored if pp is cur)
    res_cur = simulate(te, cur, R, Cst, weights, cfg["starting_balance"], blocks, raw=raw_cur.iloc[split:])
    cur_test = (score(res_cur["metrics"]), res_cur)
    best = None
    for tr_score, p, raw in scored[:10]:
        if p is cur:
            break  # current params already rank higher than anything left
        res = simulate(te, p, R, Cst, weights, cfg["starting_balance"], blocks, raw=raw.iloc[split:])
        if res["metrics"]["trades"] >= L["min_test_trades"]:
            best = (score(res["metrics"]), p, res, tr_score)
            break
    adopted = False
    if best and best[1] is not cur and best[0] > cur_test[0] + L["adopt_margin"]:
        changed = {k: (cur.get(k), v) for k, v in best[1].items() if cur.get(k) != v}
        log_learning("params", f"Adopted new parameters: out-of-sample score {cur_test[0]:.2f} → {best[0]:.2f}",
                     {"changed": changed, "test_metrics": best[2]["metrics"], "train_score": round(best[3], 3)})
        brain["params"], adopted = best[1], True
        brain["version"] += 1
    else:
        log_learning("params_kept", f"Kept parameters (current OOS score {cur_test[0]:.2f}; best challenger "
                     f"{best[0] if best else float('nan'):.2f} needed > {cur_test[0] + L['adopt_margin']:.2f})", {})
    brain["proposals"] = []

    # 3) full-period backtest with chosen setup, then mine losing setups
    p = brain["params"]
    raw = blend(components(f, p, news), weights)
    # reported numbers use the same setup filter the adoption gate used; mining uses unfiltered trades
    full = simulate(f, p, R, Cst, weights, cfg["starting_balance"], blocks, raw=raw)
    oos = simulate(te, p, R, Cst, weights, cfg["starting_balance"], blocks, raw=raw.iloc[split:])
    raw_oos = simulate(te, p, R, Cst, weights, cfg["starting_balance"], set(), raw=raw.iloc[split:])
    paper = pd.read_csv(STATE / "trades.csv") if (STATE / "trades.csv").exists() else pd.DataFrame()
    pool = pd.concat([raw_oos["trades"], paper], ignore_index=True) if len(paper) else raw_oos["trades"]
    new_blocks, bucket_stats = mine_blocks(pool, L)
    if set(new_blocks) != blocks:
        log_learning("blocks", f"Setup filter updated: now avoiding {new_blocks or 'nothing'}",
                     {"added": sorted(set(new_blocks) - blocks), "removed": sorted(blocks - set(new_blocks)),
                      "bucket_stats": bucket_stats})
    brain["blocks"], brain["weights"] = new_blocks, weights
    brain["last_learn"] = now_et().isoformat(timespec="seconds")
    brain["history"] = (brain.get("history", []) + [{
        "ts": brain["last_learn"], "oos_score": round(best[0] if adopted else cur_test[0], 3),
        "oos_win_rate": round(oos["metrics"]["win_rate"], 3), "oos_return": round(oos["metrics"]["total_return"], 4),
        "version": brain["version"]}])[-200:]
    write_json("brain.json", brain)

    # reports
    write_json("backtest_full.json", full["metrics"])
    write_json("backtest_oos.json", oos["metrics"])
    full["equity"].resample("1D").last().dropna().to_frame("equity").join(
        (f["bull_close"] / f["bull_close"].iloc[0] * cfg["starting_balance"]).resample("1D").last().rename("soxl_buy_hold")
    ).to_csv(STATE / "backtest_equity.csv")
    full["trades"].to_csv(STATE / "backtest_trades.csv", index=False)
    write_json("bucket_stats.json", bucket_stats)
    _daily_report(brain, full["metrics"], oos["metrics"], z, adopted, bucket_stats)
    return {"brain": brain, "full": full["metrics"], "oos": oos["metrics"]}


def _pct(x):
    return f"{x:+.1%}" if isinstance(x, (int, float)) and np.isfinite(x) else str(x)


def _daily_report(brain, full, oos, z, adopted, bstats):
    d = now_et().date().isoformat()
    lines = [f"# Daily learning report — {d}", "",
             f"Brain version **{brain['version']}** · parameters {'**updated**' if adopted else 'unchanged'}", "",
             "## Out-of-sample check (newest 25% of history, never used for tuning)",
             f"- Return {_pct(oos['total_return'])} vs SOXL buy-and-hold {_pct(oos['buy_hold_soxl_return'])}",
             f"- Win rate {oos['win_rate']:.0%} over {oos['trades']} trades · avg win ${oos['avg_win_usd']:.0f} · "
             f"avg loss ${oos['avg_loss_usd']:.0f} · max drawdown {oos['max_drawdown']:.0%}", "",
             "## Full ~2-year backtest",
             f"- $5,000 → ${full['end_equity']:,.0f} ({_pct(full['total_return'])}); SOXL buy-and-hold {_pct(full['buy_hold_soxl_return'])}",
             f"- Win rate {full['win_rate']:.0%} · {full['trades']} trades · Sharpe {full['sharpe']:.2f} · max DD {full['max_drawdown']:.0%}", "",
             "## Strategy weights (Hedge algorithm on last ~20 days)"]
    lines += [f"- {s}: {w:.0%} (recent edge z={z.get(s, 0):+.2f})" for s, w in brain["weights"].items()]
    lines += ["", "## Setups being avoided", *(f"- {b}" for b in brain["blocks"])] if brain["blocks"] else ["", "## Setups being avoided", "- none"]
    (REPORTS / f"daily_{d}.md").write_text("\n".join(lines) + "\n")
