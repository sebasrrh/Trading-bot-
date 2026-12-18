# Phase 0: the existing system (what the quantum research must not touch)

Branch for this research: `research/quantum-crypto-engine`, created from
`claude/lucid-babbage-jirkf5` at commit "Kalshi paper: 12-hour pause after
+$150 profit". The live bot keeps running from `claude/lucid-babbage-jirkf5`.

## What the bot is

A research and paper-trading system for Kalshi's 15-minute BTC contract
(`KXBTC15M`): it estimates P(S_T >= K) at each 15-minute UTC boundary and
places **paper** bets against Kalshi's quotes. There is no order placement
anywhere in the repository and no exchange or Kalshi trading key.

| Part | Module | Role |
|---|---|---|
| Events, clock | `btc15m/core.py` | event schema, window ids |
| Features | `btc15m/state_engine.py`, `quant_indicators.py` | incremental, zero-lookahead market state; the only feature implementation (live == replay bit-exact) |
| Data | `data_pipeline.py`, `recorder.py`, `live_feed.py` | synthetic generator, recorder, Coinbase / Bitstamp / Binance feeds |
| Models | `models_calibration.py` | analytic digital (`p_base`), LightGBM residual, calibration (`p_cal`) |
| Validation | `validation_ev.py` | purged walk-forward, scoring, `DecisionEngine` (paper rules) |
| Live engine | `live_scorer.py` | scoring loop, safe mode, paper accounts, persistence |
| Kalshi | `kalshi.py` | read-only quotes, official strike and result |
| Settlement gap | `basis.py`, `composite.py` | Coinbase vs Kalshi index correction, multi-venue composite |
| Third strategy | `ta_strategy.py` | technical-indicator classifiers (paper) |
| Order-book study | `lob_hawkes.py` | LOB events, multivariate Hawkes (least squares + l1) |
| Dashboard | `web_dashboard.py`, `dashboard.html` | read-only web view |
| Report | `paper_report.py` | paper P&L and agreement with Kalshi |

## Frozen pieces (the quantum work changes none of them)

- Paper rules: `kalshi_paper_config()` in `validation_ev.py` (edge 3 points,
  quarter Kelly, 5 % per window, one entry per window, 30-870 s, no daily
  stop, 12-hour pause after +$150). A change there resets paper accounts.
- Live features and models: `state_engine.py`, `models_calibration.py`.
- Recordings and ledgers: `live_v2/` on the user's Mac (`paper_fills.jsonl`,
  `paper_state.json`, `settlements.jsonl`, raw recordings).
- The bot's configuration and CLI defaults.

## Tests before this work

58 tests, all passing (`python -m pytest -q tests`): feeds, depth sync,
indicators, live == replay parity, validation, Kalshi paper fills and
settlement, settlement-gap filter, take-profit pause, TA strategy,
LOB / Hawkes, web dashboard.

## Existing 15-minute prediction

- `p_base`: analytic probability of finishing above the strike (diffusion
  with realized-volatility anchor, avg60 settlement rule).
- `p_cal`: LightGBM residual on microstructure features, calibrated.
- Paper results on the user's data so far: Kalshi's own price had a lower
  Brier score than both (0.146 vs 0.158 / 0.159), and most losses came from
  the Coinbase vs settlement-index gap.

## Isolation of the quantum package

- Code: `btc15m/quantum/` only; tests: `tests/test_quantum.py`.
- Nothing in the live engine, dashboard or paper accounts imports it.
- It reads market data (1-minute candles) and writes only to its own output
  folder (`artifacts_quantum/` by default).
- Removing the folder and the test file restores the previous state exactly.
- No new dependency: circuits run on an exact numpy statevector simulator,
  so it works on the user's Python 3.14 without PennyLane or Qiskit wheels.
