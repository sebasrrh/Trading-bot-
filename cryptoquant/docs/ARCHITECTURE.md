# Architecture

## 1. Design principles

1. **Point-in-time correctness over everything.** Every value used at decision time `t`
   must have been *knowable* at `t`. Rows carry an `available_at` notion (candle close +
   grace, publication time, data vintage). Features are built from data with
   `available_at <= t`; labels are built from data after `t` and never flow back.
2. **NO_TRADE is the default.** Every component can veto. A trade happens only when
   data quality, regime, signal, model, cost, liquidity and risk checks all pass.
3. **Fail closed.** Bad config → no start. Stale data → NO_TRADE. Safety check fails →
   halt. Corrupt kill-switch file → still halted.
4. **One simulator.** The backtester and the paper trader share the same execution
   simulator and cost model, so backtest and forward results are comparable.
5. **Reproducibility.** Strategies are identified by name + config hash, models by
   version + feature-set hash + training window; seeds are fixed; every decision,
   including every rejection, is persisted.
6. **Controlled learning.** Models are retrained on a schedule, never in response to
   a single loss; a challenger replaces the champion only after out-of-sample proof.

## 2. Component map

```
                ┌─────────────────────── external (optional) ─────────────────────┐
                │ CoinGlass   CoinGecko   CryptoPanic   FRED/ALFRED   LLM (classify)│
                └──────┬──────────┬──────────┬──────────────┬──────────────┬──────┘
                       │ providers/ (unified adapter interface, missing = missing)
 Binance (public) ─► [1] data.collector ──► [2] data.history ──► SQLite (db/)
   REST + WS             (closed candles,      (gaps, dupes,         ▲
                          book, trades)         freshness report)    │ every step persists
                                   │                                 │
          ┌────────────────────────┼──────────────────────┐          │
          ▼                        ▼                      ▼          │
  [3] indicators        [4] microstructure       [5] derivatives  [6] news
          │                 (spread, depth,           (funding,     (dedup cluster,
          ▼                  OBI, CVD, impact)         OI, liqs)     LLM label)
  [7] regime ─────────────────────┬──────────────────────┴─────────────┘
          │                       ▼
          └──────────► [8] signals (rule-based)   [9] ml (features → calibrated preds)
                                  │                        │
                                  ▼                        ▼
                         [10] decision engine: LONG | NO_TRADE + reasons
                                  │
                                  ▼
                         [11] risk engine (absolute veto, sizing, limits, kill switch)
                                  │
                                  ▼
                    safety.OrderGuard ──► [12] execution (paper simulator)
                                  │
                                  ▼
          [13] feedback (resolve outcomes, calibration, drift) ──► [14] training
                                  │                                  (champion/challenger)
                                  ▼
                         [15] dashboard (Streamlit, read-only)
```

Backtesting (`backtest/`) replays history through components 3–12 with the same code.

## 3. Package layout

```
cryptoquant/
  config/default.yaml      all tunables (hypotheses), no secrets
  .env.example             execution flags + secrets template
  src/cryptoquant/
    config.py              load/merge/validate; invariants as typed literals
    safety.py              execution-mode gate, OrderGuard, kill switch
    logging_setup.py       JSON logs, UTC, secret redaction
    cli.py                 operator commands
    core/                  types, UTC time utilities, errors (no I/O)
    db/                    schema, engine/session, idempotent helpers
    data/ providers/ indicators/ microstructure/ derivatives/ news/ regime/
    signals/ ml/ decision/ risk/ execution/ backtest/ feedback/ training/ dashboard/
    forward/               Phase 6: frozen rule + fingerprint, step, ledger, report
  forward_ledger/          append-only forward observations (committed after each run)
  tests/
  docs/
```

Each component depends only on `core`, `config` and narrow interfaces of upstream
components, so each is testable with synthetic inputs.

## 4. Time and data conventions

* All timestamps: UTC epoch **milliseconds** (`int`). Naive `datetime` is rejected.
* A candle is identified by its open time and covers `[open, open + tf)`. It is final
  only when `now >= open + tf + grace`. `Candle` objects represent finalized candles
  only; the in-progress candle is never stored as one.
* Decision bars are 15m. A decision at the close of bar `t` may use: closed 15m bars
  `<= t`, closed 1h/4h bars whose close `<= t` (never the in-progress higher-TF bar),
  order book / trade flow observed up to `t + latency`.
* Fills are simulated after `t + latency`, against the book or next prices, never at
  bar `t`'s close.

## 5. Safety layers

| Layer | Mechanism |
|---|---|
| Config | Leverage, shorting, averaging down, martingale, up-sizing to minimums are typed literals: any other value fails startup. Risk per trade capped at 2%. |
| Config source | Secrets and mode flags are rejected if found in YAML; env only. Malformed booleans abort. |
| Mode gate | Paper default. Both flags true or both false → halted. Live requires credentials, an exact confirmation phrase and an implemented adapter (deliberately absent). |
| Order guard | Re-evaluates safety on every order, so a kill switch applies to the next order. Live orders additionally need a per-order manual confirmation; in this build they always raise. |
| Kill switch | File in the data dir; survives restarts; released only with an explicit CLI acknowledgement. |
| Exchange client | Market-data client refuses to start with credentials; CCXT's private base URL points at an unroutable `.invalid` host; only public endpoints are wrapped. |
| Idempotency | Unique `client_order_id`, `trade_uid`, candle and decision keys. |

## 6. Database

SQLite (WAL mode, foreign keys on) now; the schema uses only portable types and the
repository supports PostgreSQL `ON CONFLICT`. Tables:

| Group | Tables |
|---|---|
| Market data | `candles`, `trade_flow_bars`, `orderbook_snapshots`, `market_metadata`, `derivatives_metrics`, `macro_observations`, `news_events`, `data_quality_events` |
| Research | `strategy_configs`, `model_versions`, `model_performance`, `holdout_access`, `predictions` |
| Trading | `decisions`, `orders`, `fills`, `trades` |
| Account/risk | `account_balances`, `daily_performance`, `risk_events`, `system_state` |

`holdout_access` is a ledger of every evaluation on the untouched test set, so the
number of looks at the holdout is auditable. `macro_observations` stores data vintages
(`realtime_start`) so revised macro figures cannot leak into the past.

## 7. Validation methodology (Phases 5–6, 8)

* Chronological split: train → validation → **untouched test** (final ~20%).
* Walk-forward with purging and an embargo ≥ label horizon (enforced in config).
* Labels: triple-barrier (TP / SL / time limit) on net-of-cost returns, plus
  regression targets (net return, MAE, MFE).
* Probability calibration fitted on out-of-sample folds only.
* Every experiment is logged with a trial count; reported Sharpe ratios are
  accompanied by a deflated Sharpe ratio to account for multiple testing.
* Benchmarks: no-trade, buy-and-hold, EMA crossover, logistic baseline, LightGBM.
* Cost stress: fees ×1/1.5/2, slippage ×1/2/4. A strategy that only works at ×1 is rejected.
* Lookahead tests: truncation invariance (features at `t` identical when data after
  `t` is deleted) and shuffled-future tests.

## 8. Phase plan

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 1 | Skeleton, config, safety, logging, DB, docs, tests | ✅ done |
| 2 | Binance collector (REST+WS), backfill, gap/dupe/freshness checks, metadata | ✅ done (see docs/DATA.md) |
| 3 | Indicators, regime classifier, rule-based strategies | ✅ done (truncation tests pass on synthetic and real data) |
| 4 | Order book/microstructure, liquidity verdict, impact model | ✅ done (see docs/LIQUIDITY.md) |
| 5 | Backtester, cost model, benchmarks, walk-forward | ✅ done: both strategies REJECTED (see docs/BACKTEST_RESULTS.md) |
| 6 | (modified by the owner) Forward validation of the frozen 4h EMA crossover benchmark, paper only | ⏳ running: docs/FORWARD_PROTOCOL.md; ≥ 12 weeks, extended until enough trades |
| 7 | Features, labels, models, calibration; paper engine on live data | Not started: needs a new, independently tested hypothesis and owner approval |
| 8 | Feedback, drift, retraining, champion/challenger | Promotion rules tested |
| 9 | Streamlit dashboard | All panels on real DB data |
| 10 | Integration tests, performance evaluation | Report with honest statistics |
