"""SOXL/SOXS self-learning trader — dashboard (Streamlit, phone-friendly).
Reads the bot's state files. On Streamlit Cloud it pulls fresh files from GitHub every 5 minutes
if GH_REPO (and GH_TOKEN for private repos) are set in the app's secrets; otherwise reads local files."""
import io
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="SOXL/SOXS Auto-Trader", page_icon="📈", layout="wide")
ROOT = Path(__file__).parent
START, GOAL = 5000, 10000


def _secret(k):
    try:
        return st.secrets.get(k) or os.getenv(k)
    except Exception:
        return os.getenv(k)


REPO = _secret("GH_REPO") or "SanCoder2026/soxl-auto-trader"
BRANCH = _secret("GH_BRANCH") or "bot-data"


@st.cache_data(ttl=300)
def fetch(path: str):
    """Bot state lives on the bot-data branch (public raw URLs, no token needed)."""
    try:
        r = requests.get(f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{path}", timeout=15)
        if r.status_code == 200:
            return r.text
    except Exception:
        pass
    p = ROOT / path
    return p.read_text() if p.exists() else None


@st.cache_data(ttl=300)
def list_reports():
    try:
        r = requests.get(f"https://api.github.com/repos/{REPO}/contents/reports?ref={BRANCH}", timeout=15)
        if r.status_code == 200:
            return sorted([x["name"] for x in r.json() if x["name"].endswith(".md")], reverse=True)
    except Exception:
        pass
    d = ROOT / "reports"
    return sorted([p.name for p in d.glob("*.md")], reverse=True) if d.exists() else []


def csv(name):
    t = fetch(f"state/{name}")
    return pd.read_csv(io.StringIO(t)) if t else pd.DataFrame()


def js(name, default=None):
    t = fetch(f"state/{name}")
    return json.loads(t) if t else default


ledger = js("ledger.json", {})
brain = js("brain.json", {})
b2 = js("brain_v2.json", {})
eq, trades, sig, news = csv("equity.csv"), csv("trades.csv"), csv("decisions.csv"), csv("news.csv")
bt_full, bt_oos = js("backtest_full.json", {}), js("backtest_oos.json", {})
log_t = fetch("state/learning_log.jsonl") or ""
learn_log = [json.loads(x) for x in log_t.splitlines() if x.strip()]

equity = float(eq.equity.iloc[-1]) if len(eq) else START
st.title("📈 SOXL / SOXS Self-Learning Trader")
mode = ledger.get("broker", "not started")
st.caption(f"Paper trading · engine: **{mode}** · last update: {ledger.get('updated', '—')} ET · "
           f"engine: strategy tournament v2 · data through {b2.get('data_through', '—')} · refreshes every 5 min")
if ledger.get("goal_reached"):
    st.success(f"🎯 Goal reached on {ledger['goal_reached'][:10]} — ready to discuss live trading.")

c1, c2, c3 = st.columns(3)
c1.metric("Paper equity", f"${equity:,.2f}", f"{equity / START - 1:+.2%}")
pos = ledger.get("position")
c2.metric("Position", pos["symbol"] if pos else "CASH", f"{pos['qty']:.3f} sh @ ${pos['entry_px']:.2f}" if pos else None)
c3.metric("Goal $10,000", f"{min(max((equity - START) / (GOAL - START), 0), 1):.0%}")
st.progress(min(max((equity - START) / (GOAL - START), 0.0), 1.0))

n = len(trades)
wins = trades[trades.pnl > 0] if n else trades
loss = trades[trades.pnl <= 0] if n else trades
k1, k2, k3, k4 = st.columns(4)
k1.metric("Win rate", f"{len(wins) / n:.0%}" if n else "—", f"{n} trades")
k2.metric("Avg win", f"${wins.pnl.mean():,.0f}" if len(wins) else "—")
k3.metric("Avg loss", f"${loss.pnl.mean():,.0f}" if len(loss) else "—")
dd = float((eq.equity / eq.equity.cummax() - 1).min()) if len(eq) else 0
k4.metric("Max drawdown", f"{dd:.1%}")
try:
    import numpy as _np
    _today = pd.Timestamp.now(tz="America/New_York").date().isoformat()
    _used = sum(1 for x in ledger.get("day_trades", []) if _np.busday_count(x, _today) < 5)
except Exception:
    _used = 0
st.caption(f"Rules: regular hours only (9:30–4:00 ET) · day trades used {_used}/3 in last 5 business days")

tabs = st.tabs(["Equity", "Trades", "🏆 Tournament", "🧠 Learning log", "Research", "News", "Reports"])

with tabs[0]:
    if len(eq):
        e = eq.copy()
        e["ts"] = pd.to_datetime(e.ts, utc=True).dt.tz_convert("America/New_York")
        e["soxl_bh"] = START * e.bull_px / e.bull_px.iloc[0]
        fig = go.Figure()
        fig.add_scatter(x=e.ts, y=e.equity, name="Bot", line=dict(width=2.5))
        fig.add_scatter(x=e.ts, y=e.soxl_bh, name="SOXL buy & hold", line=dict(dash="dot"))
        fig.add_hline(y=GOAL, line_dash="dash", annotation_text="Goal $10k")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Paper trading: the bot rebalances once near the close (~3:30–4:00 pm ET) and trims overnight-only positions after the open.")
    if len(sig):
        last = sig.iloc[-1]
        tot = float(last.total)
        st.markdown(f"**Latest decision** ({last.ts}, {last.phase}): target **{abs(tot):.0%} of equity in "
                    f"{'SOXL' if tot > 0 else 'SOXS' if tot < 0 else 'CASH'}** (daily {float(last.daily):+.0%}, overnight-only {float(last.overnight):+.0%})")

with tabs[1]:
    if n:
        t = trades.copy()
        t["pnl"] = t.pnl.round(2)
        t["pnl_pct"] = (t.pnl_pct * 100).round(2)
        st.dataframe(t[["side", "entry_time", "entry_px", "exit_time", "exit_px", "qty", "pnl", "pnl_pct", "reason", "bucket"]]
                     .iloc[::-1], width="stretch", hide_index=True)
        st.bar_chart(trades.reason.value_counts())
    else:
        st.info("No closed trades yet.")

with tabs[2]:
    if b2:
        st.markdown(f"**Capital is split equally across the top {len(b2.get('chosen', []))} strategy families** "
                    f"(picked {b2.get('selected_on')}, re-picked yearly — the cadence that won walk-forward tests).")
        for c in b2.get("chosen", []):
            st.markdown(f"- `{c}`")
        tg = b2.get("target", {})
        st.metric("Current target", f"{tg.get('daily', 0) + tg.get('overnight', 0):+.0%} of equity",
                  f"daily {tg.get('daily', 0):+.0%} · overnight-only {tg.get('overnight', 0):+.0%} (+SOXL / −SOXS)")
        mk = b2.get("market")
        if mk:
            st.caption(f"Market {mk['date']}: SOX {mk['sox']:,.0f} vs 200-day avg {mk['sma200']:,.0f} ({mk['sox_vs_sma200']:+.1%}) · "
                       f"20d vol {mk['vol20']:.0%} (pct {mk['vol20_pct']:.0%}) · VIX {mk['vix']:.1f}")
        fam = pd.DataFrame(b2.get("families", {})).T
        if len(fam):
            st.subheader("Family champions (nightly re-scored)")
            st.dataframe(fam.sort_values("score", ascending=False), width="stretch")
        lb = pd.DataFrame(b2.get("leaderboard", []))
        if len(lb):
            st.subheader(f"Leaderboard — top 20 of {b2.get('n_configs')} configs")
            st.dataframe(lb, width="stretch", hide_index=True)
        te = csv("tournament_equity_monthly.csv")
        if len(te):
            te = te.rename(columns={te.columns[0]: "date"}).set_index("date")
            st.caption("Chosen portfolio vs SOXL since 2010 — IN-SAMPLE (picked with hindsight); see Research tab for honest walk-forward numbers")
            st.line_chart(te, height=260)
    else:
        st.info("Tournament runs nightly.")

with tabs[3]:
    for x in reversed(learn_log[-60:]):
        st.markdown(f"**{x['ts'][:16]}** · `{x['type']}` — {x['detail']}")
        if x.get("evidence"):
            with st.expander("evidence"):
                st.json(x["evidence"])

with tabs[4]:
    st.markdown("Walk-forward research: every year, strategies are chosen using only earlier data, then traded on the "
                "unseen year. These are the honest numbers the bot's design is based on.")
    for name in ("lab3_summary.md", "lab2_summary.md", "lab4_summary.md", "research_summary.md"):
        t = fetch(f"research/{name}")
        if t:
            with st.expander(name.replace("_summary.md", "").upper(), expanded=name == "lab3_summary.md"):
                st.markdown(t)

with tabs[5]:
    spend = js("llm_spend.json", {})
    if spend:
        budget = 100.0
        sp = float(spend.get("spent", 0))
        mode = "stopped" if sp >= 0.95 * budget else ("saver" if sp >= 0.8 * budget else "full")
        b1, b2, b3 = st.columns(3)
        b1.metric("Claude spend this cycle", f"${sp:,.2f}", f"since {spend.get('cycle_start', '?')}")
        b2.metric("Monthly budget", f"${budget:,.0f}", f"{sp / budget:.1%} used")
        b3.metric("Mode", mode, f"{spend.get('calls', 0)} calls")
        st.progress(min(sp / budget, 1.0))
        if spend.get("by_model"):
            st.dataframe(pd.DataFrame(spend["by_model"]).T, width="stretch")
    if len(news):
        nn = news.copy()
        nn["ts"] = pd.to_datetime(nn.ts, utc=True)
        st.line_chart(nn.set_index("ts")[["score", "event_risk"]])
        st.dataframe(nn[["ts", "score", "confidence", "event_risk", "drivers", "in_tokens", "out_tokens"]].iloc[::-1],
                     width="stretch", hide_index=True)
        st.caption(f"Claude tokens used for news so far: {int(nn.in_tokens.sum()):,} in / {int(nn.out_tokens.sum()):,} out")
    else:
        st.info("News scoring starts once ANTHROPIC_API_KEY is set.")

with tabs[6]:
    reps = list_reports()
    if reps:
        pick = st.selectbox("Report", reps)
        st.markdown(fetch(f"reports/{pick}") or "")
    else:
        st.info("Daily learning reports appear after the first nightly run; Claude's weekly review on Saturdays.")

if st.button("🔄 Refresh now"):
    st.cache_data.clear()
    st.rerun()
