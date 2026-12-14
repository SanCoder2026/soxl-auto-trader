"""Weekly review with Claude Sonnet (one call per week). Claude reads a compact summary,
writes a plain-English learning report, and may propose up to 3 parameter sets.
Proposals are NOT trusted directly: the nightly learner backtests them out-of-sample
and adopts one only if it beats the current setup ("LLM proposes, backtest disposes")."""
from __future__ import annotations

import json
import re

import pandas as pd

from .core import REPORTS, STATE, has_claude, load_config, now_et, read_json, read_jsonl, write_json
from .learner import load_brain
from .signals import SPACE


def paper_metrics(cfg) -> dict:
    m = {"trades": 0}
    eq_p, tr_p = STATE / "equity.csv", STATE / "trades.csv"
    if eq_p.exists():
        eq = pd.read_csv(eq_p)
        if len(eq):
            m.update(equity=float(eq.equity.iloc[-1]),
                     return_pct=float(eq.equity.iloc[-1] / cfg["starting_balance"] - 1),
                     max_drawdown=float((eq.equity / eq.equity.cummax() - 1).min()),
                     soxl_change_same_period=float(eq.bull_px.iloc[-1] / eq.bull_px.iloc[0] - 1))
    if tr_p.exists():
        t = pd.read_csv(tr_p)
        if len(t):
            w, lo = t[t.pnl > 0], t[t.pnl <= 0]
            m.update(trades=len(t), win_rate=round(len(w) / len(t), 3),
                     avg_win=round(float(w.pnl.mean()), 2) if len(w) else 0,
                     avg_loss=round(float(lo.pnl.mean()), 2) if len(lo) else 0,
                     exit_reasons=t.reason.value_counts().to_dict(),
                     last_10=t.tail(10)[["side", "entry_time", "pnl", "reason", "bucket"]].to_dict(orient="records"))
    return m


def summary(cfg) -> dict:
    from .tournament import ALL_FAMILIES, load_brain as load_v2
    b2 = load_v2()
    brain = {"params": {}, "weights": {}, "blocks": []}
    week_ago = (now_et() - pd.Timedelta(days=7)).isoformat()
    logs = [{"type": x["type"], "detail": x["detail"]} for x in read_jsonl("learning_log.jsonl") if x["ts"] >= week_ago][-15:]
    news = pd.read_csv(STATE / "news.csv").tail(20) if (STATE / "news.csv").exists() else pd.DataFrame()
    return {
        "paper": paper_metrics(cfg),
        "tournament": {k: b2.get(k) for k in ("chosen", "selected_on", "target", "market", "families", "leaderboard",
                                                "portfolio_stats_since_2010_IN_SAMPLE")},
        "families_and_param_grids": {fm: {k: v for k, v in pr.items()} for fm, (fn, pr) in ALL_FAMILIES.items()},
        "learning_log_last_week": logs,
        "news_recent": news[["ts", "score", "drivers"]].to_dict(orient="records") if len(news) else [],
        # nightly signal tracker: which indicators still predict next-day SOXL (compact: IC/t for all & last year)
        "signal_tracker": {k: {c: (round(v, 3) if isinstance(v, float) else v) for c, v in row.items()
                               if c in ("ic_1d_all", "ic_1d_1y", "ic_1d_3m", "t_1d_all", "t_1d_1y", "weight")}
                           for k, row in read_json(STATE / "signal_ic.json", {}).get("table", {}).items()},
    }


PROMPT = """You are the weekly reviewer for an automated SOXL/SOXS paper-trading system ($5,000 start, goal $10,000).
It runs a strategy tournament: daily-bar strategy families compete; capital goes to the top-3 families, re-selected yearly
(the cadence that won walk-forward tests 2000-2026). Be honest and skeptical: small samples, luck, overfitting,
leveraged-ETF decay. Write concise markdown (<= 400 words): Performance, Tournament standings, What is not working,
Risks next week, Suggested experiments. Then ONE fenced ```json block:
{"proposals": [ {"family": "<existing family>", "params": {<all params of that family>}} ]}
with 0-3 NEW parameter combinations (values may lie between/beyond the grid) worth adding to the tournament. Data:
"""


def _proposals(text):
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    try:
        return json.loads(m.group(1)).get("proposals", [])[:3] if m else []
    except Exception:
        return []


POSTMORTEM = """You do the nightly post-mortem for an automated SOXL/SOXS paper trader. Look at today's decisions and
closed trades: which entries/exits were good or bad and why (signal components, session, volatility, news).
Be concrete and skeptical; one day is a tiny sample. <= 200 words markdown, no JSON. Data:
"""


def run_postmortem() -> str | None:
    """Nightly Sonnet post-mortem — only in 'full' budget mode and only on days with activity."""
    from .core import BudgetExceeded, claude_call, llm_budget, log_learning
    cfg = load_config()
    if not (cfg["llm"]["enabled"] and has_claude()) or llm_budget()["mode"] != "full":
        print("[postmortem] skipped (no key or budget saver mode)")
        return None
    today = now_et().date().isoformat()
    sig = pd.read_csv(STATE / "decisions.csv") if (STATE / "decisions.csv").exists() else pd.DataFrame()
    tr = pd.read_csv(STATE / "trades.csv") if (STATE / "trades.csv").exists() else pd.DataFrame()
    sig = sig[sig.ts.astype(str).str.startswith(today)] if len(sig) else sig
    tr = tr[tr.exit_time.astype(str).str.startswith(today)] if len(tr) else tr
    if not len(sig) and not len(tr):
        print("[postmortem] no activity today — no Claude call")
        return None
    if (REPORTS / f"postmortem_{today}.md").exists():
        print("[postmortem] already written today — no Claude call")
        return None
    flat = not len(tr) and "total" in sig and (sig["total"].astype(float).abs() < 1e-9).all()
    if flat and not (read_json(STATE / "ledger.json", {}) or {}).get("position"):
        print("[postmortem] in cash all day with a flat target — nothing to review, no Claude call")
        return None
    news = pd.read_csv(STATE / "news.csv") if (STATE / "news.csv").exists() else pd.DataFrame()
    news = news[news.ts.astype(str).str.startswith(today)] if len(news) else news
    data = {"date": today, "decisions": sig.tail(40).to_dict(orient="records"), "closed_trades": tr.to_dict(orient="records"),
            "news": news[["ts", "score", "event_risk", "drivers"]].to_dict(orient="records") if len(news) else [],
            "tournament_picks": __import__("trader.tournament", fromlist=["x"]).load_brain().get("chosen")}
    try:
        text, usage = claude_call(cfg["llm"]["postmortem_model"], 900,
                                  [{"role": "user", "content": POSTMORTEM + json.dumps(data, separators=(",", ":"), default=str)}],
                                  purpose="postmortem")
    except BudgetExceeded as e:
        print(f"[postmortem] {e}")
        return None
    props = []
    body = re.sub(r"```json.*?```", "", text, flags=re.S).strip()
    (REPORTS / f"postmortem_{today}.md").write_text(
        f"# Nightly post-mortem — {today}\n\n{body}\n\n---\n*{cfg['llm']['postmortem_model']} · "
        f"{usage.input_tokens}+{usage.output_tokens} tokens · notes only*\n")
    log_learning("postmortem", f"Claude post-mortem of today's {len(tr)} closed trade(s)", {"proposals": props})
    return body


def run_review() -> str | None:
    cfg = load_config()
    s = summary(cfg)
    d = now_et().date().isoformat()
    # One Opus review per week: GitHub's cron can fire hours late (Dec 13: the Sat 9am cron ran at Sun 00:29 after the
    # heartbeat had already run it), so check every review written in the last 5 days, not just today's file.
    from datetime import date as _date, timedelta as _td
    today = now_et().date()
    for wk in REPORTS.glob("weekly_*.md"):
        try:
            wd = _date.fromisoformat(wk.stem.split("_", 1)[1])
        except ValueError:
            continue
        if today - _td(days=5) <= wd <= today and wk.read_text().startswith("# Weekly AI review"):
            print(f"[review] Claude review already written {wd} — no second Opus call this week")
            return None
    if not (cfg["llm"]["enabled"] and has_claude()):
        print("[review] no ANTHROPIC_API_KEY — writing data-only weekly summary")
        (REPORTS / f"weekly_{d}.md").write_text(f"# Weekly summary {d}\n\n```json\n{json.dumps(s, indent=1, default=str)}\n```\n")
        return None
    from .core import BudgetExceeded, claude_call
    try:
        text, usage = claude_call(cfg["llm"]["weekly_model"], 3200,
                                  [{"role": "user", "content": PROMPT + json.dumps(s, separators=(",", ":"), default=str)}], purpose="weekly_review")
    except BudgetExceeded as e:
        print(f"[review] {e}")
        return None
    proposals = _proposals(text)
    from .tournament import ALL_FAMILIES
    from .tournament import load_brain as load_v2
    b2 = load_v2()
    ok = [p for p in proposals if isinstance(p, dict) and p.get("family") in ALL_FAMILIES and
          set(p.get("params", {})) == set(ALL_FAMILIES[p["family"]][1])]
    b2["candidates"] = (b2.get("candidates", []) + ok)[-8:]
    write_json("brain_v2.json", b2)
    proposals = ok
    report = re.sub(r"```json.*?```", "", text, flags=re.S).strip()
    report += f"\n\n---\n*Claude {cfg['llm']['weekly_model']} · {usage.input_tokens}+{usage.output_tokens} tokens · " \
              f"{len(proposals)} candidate strategy config(s) entered into tonight's tournament.*\n"
    (REPORTS / f"weekly_{d}.md").write_text(f"# Weekly AI review — {d}\n\n" + report)
    from .core import log_learning
    log_learning("weekly_review", f"Claude weekly review written; {len(proposals)} parameter proposal(s) queued for testing",
                 {"proposals": proposals})
    return report
