# Lab 17 — trading outside 9:30–16:00: does it help?

SOXL 30-min bars from Alpaca (sip), 2016-01-04 → 2026-11-30, 2743 trading days. Positions = live method (walk-forward top-3 yearly picks). Extended-hours fills pay +0.15% extra.

## A. Is after-hours / pre-market price informative? (SOXL, 2016–2026)

Days: 2742. Close→open move split: after-hours (16:00–20:00) mean +0.068%/day, 20:00→open mean +0.219%/day; total overnight +0.290%/day; open→close +0.041%/day.
Share of overnight variance that has already happened by 20:00: 16%; by 09:00 pre-market: 94% (R² of 9:00 gap vs full gap).

Does the after-hours / pre-market move predict the regular session (open→close)?

| Signal bucket | days | next open→close mean | % up |
|---|---|---|---|
| after-hours ≤ −3% | 74 | -0.91% | 47% |
| after-hours −3%…+3% | 2582 | +0.07% | 52% |
| after-hours ≥ +3% | 86 | +0.03% | 57% |
| 9:00 gap ≤ −5% | 171 | -0.34% | 43% |
| 9:00 gap −5%…−2% | 390 | -0.16% | 52% |
| 9:00 gap ±2% | 1449 | +0.10% | 52% |
| 9:00 gap +2%…+5% | 527 | +0.11% | 55% |
| 9:00 gap ≥ +5% | 205 | +0.17% | 53% |

Correlations: after-hours vs next open→close +0.046; 9:00 gap vs open→close +0.034; 9:00 gap vs 9:00→open +0.074.

## B. Trading in extended hours vs acting at the 9:30 open

Current bot (regular hours only): 2016–2026: CAGR +19.4%, MaxDD -65%, Sharpe 0.58 · 2016–2020: CAGR +22.6%, MaxDD -32%, Sharpe 0.76 · 2021–2026: CAGR +16.7%, MaxDD -65%, Sharpe 0.49

| Rule | Executed | CAGR 16–26 | MaxDD | Sharpe | CAGR 16–20 | CAGR 21–26 | signals | ext trades | day trades |
|---|---|---|---|---|---|---|---|---|---|
| Overnight leg: sell at 09:00 pre-market (not 9:30) | extended hours | +13.8% | -68% | 0.46 | +15.2% | +12.6% | 0 | 1944 | 0 |
| Overnight leg: sell at 19:30 after-hours | extended hours | +11.7% | -61% | 0.42 | +8.0% | +15.0% | 0 | 1944 | 1886 |
| After-hours stop: 17:00 price ≤ −3% → sell all | extended hours | +17.7% | -63% | 0.55 | +20.4% | +15.5% | 30 | 30 | 25 |
| After-hours stop: 17:00 price ≤ −3% → sell all | 9:30 open | +18.0% | -65% | 0.55 | +20.6% | +15.8% | 30 | 0 | 0 |
| After-hours stop: 19:30 price ≤ −3% → sell all | extended hours | +17.5% | -64% | 0.54 | +16.1% | +18.7% | 53 | 53 | 49 |
| After-hours stop: 19:30 price ≤ −3% → sell all | 9:30 open | +18.2% | -65% | 0.56 | +19.9% | +16.8% | 53 | 0 | 0 |
| After-hours stop: 17:00 price ≤ −5% → sell all | extended hours | +19.6% ☑️ | -65% | 0.58 | +22.3% | +17.3% | 3 | 3 | 3 |
| After-hours stop: 17:00 price ≤ −5% → sell all | 9:30 open | +19.4% ✅ | -65% | 0.58 | +22.6% | +16.7% | 3 | 0 | 0 |
| After-hours stop: 19:30 price ≤ −5% → sell all | extended hours | +18.1% | -64% | 0.55 | +19.3% | +17.1% | 21 | 21 | 19 |
| After-hours stop: 19:30 price ≤ −5% → sell all | 9:30 open | +19.0% | -64% | 0.57 | +22.9% | +15.8% | 21 | 0 | 0 |
| After-hours stop: 17:00 price ≤ −8% → sell all | extended hours | +19.6% ☑️ | -65% | 0.58 | +22.3% | +17.3% | 3 | 3 | 3 |
| After-hours stop: 17:00 price ≤ −8% → sell all | 9:30 open | +19.4% ✅ | -65% | 0.58 | +22.6% | +16.7% | 3 | 0 | 0 |
| After-hours stop: 19:30 price ≤ −8% → sell all | extended hours | +19.5% ✅ | -65% | 0.58 | +22.7% | +16.9% | 3 | 3 | 3 |
| After-hours stop: 19:30 price ≤ −8% → sell all | 9:30 open | +19.4% ✅ | -65% | 0.58 | +22.6% | +16.7% | 3 | 0 | 0 |
| Pre-market stop: 09:00 ≤ −3% → sell all | extended hours | +22.5% ✅ | -64% | 0.65 | +24.3% | +20.9% | 341 | 341 | 0 |
| Pre-market stop: 09:00 ≤ −3% → sell all | 9:30 open | +22.8% ✅ | -64% | 0.66 | +24.9% | +21.1% | 341 | 0 | 0 |
| Pre-market stop: 09:00 ≤ −5% → sell all | extended hours | +21.8% ✅ | -60% | 0.63 | +25.1% | +19.2% | 153 | 153 | 0 |
| Pre-market stop: 09:00 ≤ −5% → sell all | 9:30 open | +21.6% ✅ | -61% | 0.63 | +24.8% | +18.9% | 153 | 0 | 0 |
| Pre-market stop: 09:00 ≤ −8% → sell all | extended hours | +20.8% ✅ | -65% | 0.61 | +24.0% | +18.2% | 58 | 58 | 0 |
| Pre-market stop: 09:00 ≤ −8% → sell all | 9:30 open | +20.4% ✅ | -65% | 0.60 | +23.5% | +17.8% | 58 | 0 | 0 |
| Pre-market stop: 09:00 ≤ −10% → sell all | extended hours | +20.9% ✅ | -65% | 0.61 | +23.2% | +18.9% | 32 | 32 | 0 |
| Pre-market stop: 09:00 ≤ −10% → sell all | 9:30 open | +20.5% ✅ | -65% | 0.60 | +23.2% | +18.2% | 32 | 0 | 0 |
| Pre-market take-profit: 09:00 ≥ +3% → sell overnight leg | extended hours | +17.5% | -67% | 0.54 | +21.2% | +14.6% | 415 | 415 | 0 |
| Pre-market take-profit: 09:00 ≥ +3% → sell all | extended hours | +10.5% | -70% | 0.39 | +17.1% | +5.2% | 415 | 415 | 0 |
| Pre-market take-profit: 09:00 ≥ +3% → sell all | 9:30 open | +15.9% | -65% | 0.52 | +21.7% | +11.2% | 415 | 0 | 0 |
| Pre-market take-profit: 09:00 ≥ +5% → sell overnight leg | extended hours | +18.6% | -67% | 0.56 | +22.3% | +15.4% | 178 | 178 | 0 |
| Pre-market take-profit: 09:00 ≥ +5% → sell all | extended hours | +16.6% | -69% | 0.53 | +20.8% | +13.2% | 178 | 178 | 0 |
| Pre-market take-profit: 09:00 ≥ +5% → sell all | 9:30 open | +18.8% | -66% | 0.57 | +22.0% | +16.1% | 178 | 0 | 0 |

✅ = beats the current bot on CAGR, Sharpe and drawdown over 2016–26 AND on CAGR in both halves. ☑️ = beats it over the full period only.

## Same signal, extended hours minus 9:30 open

| Rule | CAGR gain from trading early | MaxDD change |
|---|---|---|
| Pre-market stop: 09:00 ≤ −8% → sell all | +0.4% | +0% |
| Pre-market stop: 09:00 ≤ −10% → sell all | +0.4% | +0% |
| Pre-market stop: 09:00 ≤ −5% → sell all | +0.3% | +1% |
| After-hours stop: 17:00 price ≤ −5% → sell all | +0.2% | -0% |
| After-hours stop: 17:00 price ≤ −8% → sell all | +0.2% | -0% |
| After-hours stop: 19:30 price ≤ −8% → sell all | +0.1% | -0% |
| After-hours stop: 17:00 price ≤ −3% → sell all | -0.3% | +2% |
| Pre-market stop: 09:00 ≤ −3% → sell all | -0.3% | +0% |
| After-hours stop: 19:30 price ≤ −3% → sell all | -0.7% | +1% |
| After-hours stop: 19:30 price ≤ −5% → sell all | -0.9% | +1% |
| Pre-market take-profit: 09:00 ≥ +5% → sell all | -2.1% | -3% |
| Pre-market take-profit: 09:00 ≥ +3% → sell all | -5.4% | -5% |

## Verdict

Best rule: **Pre-market stop: 09:00 ≤ −3% → sell all** (9:30 open) — CAGR +22.8% vs +19.4%, MaxDD -64% vs -65%, robust in both halves: True.

