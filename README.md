# SOXL Self-Learning Auto-Trader

Paper-trades SOXL on Alpaca with a nightly strategy tournament, walk-forward research and a Streamlit dashboard (https://soxl-soxs-trader.streamlit.app/).
Bot state and research summaries live on the `bot-data` branch.
Moved here from SanCoder2026/FreeDailyPro-Blog on 2026-11-30.


Paper-trades SOXL (3x long semis) ↔ SOXS (3x short) ↔ cash with a $5,000 ledger, learns every night,
and shows everything on a Streamlit dashboard. Goal: $5,000 → $10,000 in paper before any live money.

## How it runs (no server to babysit)
| Job | When | What |
|---|---|---|
| `trade-cycle` | every 15 min, weekdays 4:00 am–8:00 pm ET | live price → stops/targets → decide on newest hourly bar → order → save state |
| `nightly-learning` | ~9:15 pm ET Mon–Fri | 2-year walk-forward backtest, strategy re-weighting, setup filter, daily report |
| `weekly-ai-review` | Saturday morning | Claude Sonnet writes the weekly report and proposes up to 3 experiments; the learner backtests them before adopting any |

All state lives in `state/`, and the bot commits it back to the repo after every job. The dashboard reads it from there.

## The trading brain
- **Five strategies**, each scoring −1 (SOXS) … +1 (SOXL): EMA trend, Donchian breakout, RSI dip-buying with trend, slow regime filter, and Claude news sentiment.
- **Blending + hysteresis:** the weighted score must pass `enter_th` to open and fall below `exit_th` to close, which avoids churning in and out.
- **Sizing:** volatility-targeted (~70% annualised), max 95% of equity, SOXS side scaled by `short_mult`, halved when Claude flags event risk (Fed, export rules, mega-cap earnings).
- **Exits:** trailing ATR stop, ATR take-profit, signal exit or flip, a 6% daily loss limit, and a 40% drawdown halt (pause 5 trading days, then half size).
- **Execution:** Alpaca paper API. Market orders in regular hours, limit orders in pre/post-market, fractional shares with a whole-share fallback. With no Alpaca keys it falls back to an internal simulator.

## Self-learning (nightly, no LLM tokens)
1. **Hedge algorithm** re-weights the strategies by their last ~20 days of shadow P&L (5% floor so none dies completely). News only earns weight after 15+ days of history.
2. **Walk-forward search:** 80 random parameter sets plus the current, default and Claude-proposed ones are tuned on the oldest 75% of data. The best one must beat the current setup on the newest 25% (never used for tuning) by a margin before it's adopted.
3. **Setup mining:** trades are bucketed by session × volatility regime × direction. A bucket with ≥20 trades, ≤30% win rate and a net loss gets blocked, and it is unblocked automatically if the evidence changes.

Every change is logged with its evidence in `state/learning_log.jsonl` (dashboard → 🧠 Learning).

## Token budget
Haiku scores only *new* de-duplicated headlines, titles only, at most every 4 hours: about 1–2k tokens per call. Sonnet runs once a week on a compact summary (~3k tokens). Expect roughly $1–3/month. Models are set in `config.yaml`.

## Setup (one time)
1. Push this folder to a GitHub repo (private is fine).
2. Repo → Settings → Secrets → Actions: add `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (from the Alpaca **paper** dashboard), and `ANTHROPIC_API_KEY`.
3. Actions tab → run **nightly-learning** once (first backtest), then **trade-cycle** runs by itself.
4. share.streamlit.io → New app → this repo → `streamlit_app.py`. In the app's Secrets add
   `GH_REPO = "you/your-repo"` and `GH_TOKEN = "<fine-grained read-only token>"` so it refreshes live.

Actions minutes: about 1,700/month on a private repo (free plan = 2,000). A public repo has unlimited minutes.

## Honest caveats
- Hourly history from Yahoo covers only ~2 years, so the backtest spans one market regime or two at most.
- Paper fills are optimistic compared with live, especially in pre/post-market.
- SOXL/SOXS lose value over time from leverage decay, and a $5k → $10k run can happen by luck. Watch the out-of-sample stats, trade count and drawdown, not just equity.
- This is software, not financial advice.

## Local commands
```
python -m trader.cli learn          # backtest + learn
python -m trader.cli cycle --force  # one trading cycle even if closed
python -m trader.cli review         # weekly Claude review
streamlit run streamlit_app.py
```
