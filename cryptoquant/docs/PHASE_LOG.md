# Phase log

## Phase 1: foundation (2026-12-14)

### Environment inspected
* Python 3.13.18, 4 CPUs, 15 GiB RAM, Linux. Repository already contains an unrelated
  TypeScript project (Tradeboard); this system lives in `cryptoquant/` and doesn't touch it.
* Full dependency stack installs and imports on Python 3.13: ccxt 4.5, pandas 3.1,
  numpy 2.5, scikit-learn 1.10, LightGBM 4.7, XGBoost 3.4, SQLAlchemy 2.1, pydantic 2.14,
  Streamlit 1.68, APScheduler 3.11, websockets 17.
* **Network:** Binance, CoinGecko, CoinGlass, CryptoPanic and FRED are blocked by the
  development environment's network policy; PyPI works. Phase 2 needs this resolved.

### Implemented
* Project packaging (`pyproject.toml`, extras `ml`, `dashboard`, `dev`), requirement files.
* `config.py`: strict, frozen, validated configuration. Safety invariants as typed literals;
  secrets/mode flags rejected in YAML; strict boolean parsing; embargo ≥ label horizon
  enforced; data dir and DB URL resolved.
* `safety.py`: execution-mode evaluation, `OrderGuard` (re-checked per order), persistent
  kill switch. Live execution is deliberately unimplemented and always blocked.
* `logging_setup.py`: JSON logs with UTC timestamps, contextual fields, secret redaction,
  rotating file handler.
* `core/`: UTC millisecond time utilities (closed-candle logic, gap enumeration), validated
  `Candle`, domain enums including rejection codes.
* `db/`: 21-table schema with idempotency keys, SQLite WAL + foreign keys, schema version
  check, idempotent candle insert, state store, risk-event recording.
* CLI: `safety-status`, `init-db`, `show-config`, `kill`, `release-kill`.
* Documented package stubs for all 15 components.

### Tests
66 tests, all passing. `ruff` clean, `mypy --strict` clean.
Coverage: config validation and invariants, env parsing, secret masking, safety modes,
live blocking with every flag set, kill switch persistence, closed-candle logic (including
an exhaustive property test), candle validation, schema creation, idempotent inserts,
duplicate order rejection, rollback, restart persistence, JSON logging/redaction, CLI.

### Assumptions
* MXN/USDT = 18.0 placeholder until an FX source is wired in.
* Binance base-tier fees of 10 bps maker/taker until fetched.
* Floats for prices/quantities in storage; exchange-precision rounding is done with
  `Decimal` in the execution layer.
* Schema migrations via `create_all` + version check; Alembic arrives with PostgreSQL.

### Open issues
* Market-data hosts must be reachable before Phase 2 can verify real data.

## Phase 2: Market data collection and verification (2026-12-14)

**Implemented**: public-only Binance client (refuses credentials, private URL unroutable),
rate-limit weight throttle, retry with full jitter / Retry-After / 418 ban handling, bulk
archive reader with SHA-256 checksum verification, history manager (backfill since listing,
exchange-confirmed gaps, cross-timeframe resample check), taker-flow bars from aggTrades,
WebSocket stream with reconnect, stale watchdog and 24h rotation, live collector, and a data
quality gate that returns rejection codes (stale, incomplete, insufficient history, clock skew,
stale order book). See `docs/DATA.md`.

**Tests**: 113 offline tests pass (+2 network tests that pass against the real API); ruff and
mypy strict are clean.

**Checks on real data**
- Backfill since 2017-08-17: 4h 20,405 / 1h 81,622 / 15m 326,477 bars; 5m and 1m since
  2024-01-01 (310,747 / 1,553,737) with zero gaps. Re-runs insert nothing and find no revisions.
- Exchange gaps confirmed by REST (not filled): 15m 33 gaps / 577 bars since listing; since 2022
  only the 2023-03-24 outage.
- Resample consistency: 1m→5m and 5m→15m 0 mismatches; 15m→1h 15 and 1h→4h 4 mismatches, all
  in 2017–2021 and caused by Binance's own coarse-timeframe data (e.g. 4h 2021-01-21 08:00).
- aggTrades rebuild kline volume, taker-buy volume and trade counts to ~1e-14 relative error.
- 11-minute live collector run: 14 closed candles, 9,567 trades, 12 flow bars, 10 book
  snapshots, one dropped connection automatically reconnected and repaired by REST, 0 invalid
  messages. All 14 streamed candles match REST exactly; streamed flow bars match 1m klines.

**Assumptions / open issues**
- `api.binance.com` returns HTTP 451 from this environment; market data uses the official
  `data-api.binance.vision` mirror. Order execution endpoints are not used (paper only).
- Account fee tier cannot be read without an API key; costs use the configured 10 bps taker.
- Futures funding / open interest endpoints are not integrated or verified yet.
- Policy for the old 15m/1h/4h inconsistencies (prefer resampling from finer data?) is left
  for Phase 3.
- After the collector stops, the quality gate reports `data_stale` by design; `collect` now
  reports the last heartbeat taken while streaming.

## Phase 3: Indicators, regimes and rule-based strategies (2026-12-15)

**Implemented**
- `indicators/core.py`: EMA, Wilder RSI/ATR/ADX(+DI/-DI), MACD, Bollinger, UTC-session
  VWAP, relative volume (current bar excluded), realized volatility, rolling percentile,
  taker-buy ratio and delta, breakouts (current bar excluded), swing-pivot market
  structure (pivot recorded only when confirmed, k bars later), gap flags.
- `indicators/frames.py`: per-timeframe indicator frames and multi-timeframe alignment.
  A higher-timeframe bar is joined only once it has closed; stale joins become NaN.
- `regime/classifier.py`: unknown > abnormal > high volatility > strong/weak bull/bear >
  sideways, from 4h trend, ADX, DI, structure and ATR% percentile, 1h true range and 15m
  return z-score.
- `signals/`: `mtf_trend_momentum_orderflow` (primary) and `mean_reversion`
  (experimental), evaluated separately. Every condition is its own column; blocks are
  reported as `insufficient_data`, `data_gap` or `regime_not_allowed`; `explain()` gives
  supporting and contradicting conditions per bar. SHORT is computed as research output
  only. Each strategy has a reproducible id `name@version#config-hash`.
- CLI: `signals`, `lookahead-check`. Config sections `indicators`, `regime`,
  `strategy.trend`, `strategy.mean_reversion` (strategies may not trade in abnormal or
  unknown regimes; the trend strategy may not trade sideways).

**Tests**: 177 offline tests pass (64 new); ruff and mypy strict clean (pandas-stubs
added). Indicators match TA-Lib, used as an independent reference, to ~1e-11.

**Checks on real data**
- Indicators vs TA-Lib on real 1h candles: identical warm-up rows, max difference
  3e-11 (Bollinger 2e-8 from TA-Lib's variance formula).
- `lookahead-check` 2018-2026, 12 random cuts (some inside a 4h bar): all 70 columns
  identical for every row before each cut.
- Signal counts since 2018-09: see `docs/RESEARCH_NOTES.md` §4.1.

**Bug found and fixed**: exchange data gaps were first folded into the `abnormal` regime
with a 200-bar window, which labelled 19% of all bars abnormal (up to 46% of 2018). Gaps
are now a separate `data_gap` block with a 50-bar window; genuine abnormal markets are
1.1% of bars.

**Assumptions / open issues**
- All thresholds are textbook defaults and were not fitted. Returns were not looked at.
- Spread/slippage is only checked live (Phase 4); backtests will use the cost model.
- Kline taker-buy volume is used as historical order flow; book-based OBI/OFI exists only
  from live collection.
- The trend strategy produces ~20 independent episodes a year: too few for a strong
  statistical test on its own.

## Phase 4: Live order book and liquidity gate (2026-12-15)

**Implemented** (details in `docs/LIQUIDITY.md`)
- Local order book from the diff-depth stream (`@depth@100ms`) plus a 1000-level REST
  snapshot, following Binance's documented procedure: buffer, snapshot, drop `u <= id`,
  apply in order, resync on any gap, crossed book or reconnect. Only the price range
  that the snapshot covered is trusted; depth outside it is reported as a lower bound.
- Every book carries its source (`rest_snapshot`, `local_book`, `partial_stream`), local
  and exchange timestamps and update id. Observed and modelled costs are separate types;
  each of fee, half spread, impact and latency is counted exactly once per side.
- Metrics: spread, microprice, depth by bps band and by level, imbalance, concentration
  (top-level share, HHI), volume-weighted spread, fill walk with impact.
- Liquidity gate with veto power and 18 reason codes (stale, disconnected, silent,
  resyncing, incomplete, insufficient coverage, wide or abnormal spread, thin book, depth
  collapse, order too large, excessive slippage, volatile book, ticker divergence, no
  baseline, internal error). It prices both the entry and the exit side and fails
  closed on any exception.
- Storage (schema v2, with migration from v1): order-book snapshots with source, coverage
  and metrics; every gate verdict in `liquidity_checks` (purpose probe / event / decision
  / manual). Phase 2 snapshots are labelled `partial_stream`, with a lower-bound note.
- CLI: `liquidity-check`, `orderbook-validate`, `liquidity-report`.

**Tests**: 226 offline tests pass (49 new), with 2 network tests deselected; ruff and
mypy strict are clean. The gate is tested in normal, thin, volatile (mid and spread),
stale, future-dated, disconnected, silent, resyncing, incomplete, narrow-coverage,
no-baseline, depth-collapse and ticker-divergence conditions. A fresh clone installs and
passes.

**Checks on real data**
- `orderbook-validate`: 8 comparisons over 80 s of the local book against independent
  REST snapshots (about 2,000 levels each): 0 mismatching levels, identical best bid and
  ask, 0 gaps, 0 corruptions. Snapshot reach is about 74-79 bps from mid.
- 30-minute collector run (01:00:43-01:30:45 UTC): 17,943 depth updates, 417,882 book
  tickers, 27,855 trades, 29 stored snapshots, 0 invalid messages, 0 sequence gaps.
- Two real WebSocket disconnects (01:10:25 and 01:27:30, "no close frame"). Both
  reconnected about 1 s later; candles were repaired by REST and the book was resynced
  within about 2-3 s. No periodic probe fell inside either outage, so the gate's answer
  during an outage was not observed live. Since then every reconnect stores one
  `event` check.
- Observed spread: 0.0022 bps (one tick); median depth within 10 bps on the thinner side
  2.5M USDT (min 1.7M).
- Probe rejection rates in that run (119 probes per size):

  | Notional (USDT) | Rejected | Reasons | Median round trip (bps) |
  |---|---|---|---|
  | 25 | 3.4% | volatile_book 3, no_baseline 1 | 22.00 |
  | 1,000 | 3.4% | same | 22.00 |
  | 10,000 | 3.4% | same | 22.00 |
  | 100,000 | 100% | order_too_large (above 1% of 10-bps depth) | 22.54 |
  | 1,000,000 | 100% | order_too_large; once excessive_slippage | 26.83 |

  The round trip is 2 × (10 bps fee + 1 bp latency) plus the observed spread and impact;
  for small sizes almost all of it is the fee.
- Rejection examples: 01:01:00 `no_baseline` (25 of 30 samples after start);
  01:01:30-01:02:00 `volatile_book` (mid moved 30.1-33.9 bps within 60 s, limit 30); 01:14:31
  1M USDT `excessive_slippage` (one side's book cost 5.53 bps, limit 5).

**Bugs found and fixed**
- Live run: a probe thread read the book while the event loop updated it (`KeyError`, 3
  failed probes). The book and monitor are now locked, the gate fails closed on a read
  error, and a regression test reproduces the race without the lock.
- The `data/` ignore rule also matched `src/cryptoquant/data/`, so the market-data package
  had never been committed. The rule is now anchored to the project root.

**Assumptions still needing live observation**: fee tier (10 bps assumed), latency
slippage (1 bp guessed), uncalibrated gate thresholds (the 30 bps volatility limit
triggered at 30.1 bps), hidden or iceberg liquidity, cancellations during our latency,
gate behaviour during an outage, modelled backtest costs that cannot be checked against
historical books. Our 25 USDT size practically never binds on depth.

## Phase 5: Quantitative evaluation and backtesting (2026-12-15)

**Method** (`docs/BACKTEST_PROTOCOL.md`, committed before any return was computed):
* Chronological periods: train 2018-09 → 2022, validation 2023-2024, and a sealed test period 2025-01 → 2026-12-14. The test set was evaluated exactly once, and the access is recorded in `holdout_access`. A second access is refused unless forced, and would be reported.
* Long only, no leverage, one position at a time. Fills are next-open market buys, ATR stops (gap fills at the open), strictly-crossed limit take-profits, Bollinger-mid target and time stop.
* Pessimistic same-bar resolution (stop first). Zero such bars occurred.
* Costs per market fill: 10 fee + 0.5 half spread + 0.5 impact + 1 latency = 12 bps, each counted once (Phase 4 `SideCost`). Take-profit limits pay the fee only.

**Implemented**:
* `backtest/engine.py` (simulator, sizing with the 0.00001 BTC step and 5 USDT minimum).
* `backtest/metrics.py` (trade and portfolio metrics; episode bootstrap; stationary block bootstrap of Sharpe; PSR; deflated Sharpe).
* `backtest/variants.py` (ablations by recombining condition columns, the random-entry pool, benchmark states).
* `backtest/study.py`: grid, walk-forward, random null, cost grid, regime and year breakdowns, test seal. The dev scope physically drops test-period candles.
* `backtest/report.py`: Markdown, with the decision rule applied mechanically.
* CLI `backtest --scope dev|test` and `backtest-report`.

**Tests**: 252 offline tests pass (26 new), with 2 network tests deselected; ruff and mypy strict are clean.
* The engine is checked against hand-computed fills, gaps, ambiguity, target, time stop, period end, re-entry, truncation invariance, sizing and minimum.
* The study tests cover the seal, test-data independence of dev results, structure, and the decision rule.
* Six real trades were checked by hand against raw candles: entry bar, stop and take-profit levels, exit bar and price all match.

**Results** (mean net bps per trade; full tables in `docs/BACKTEST_RESULTS.md`):

| | train | validation | test | test 95% CI | episodes (test) |
|---|---|---|---|---|---|
| Trend following | −28.9 | −10.1 | **−28.3** | [−48.9, −5.7] | 32 |
| Mean reversion | −27.4 | −27.2 | **−22.8** | [−30.0, −15.1] | 109 |

* Gross (zero-cost) means were −5.6 / +13.2 / −5.0 (trend) and −3.5 / −3.3 / +1.2 (mean reversion): no gross edge.
* Test portfolio return: trend −9.1% (max DD −10.3%, Sharpe −1.68), mean reversion −43.3% (max DD −44.4%, Sharpe −3.69).
* Benchmarks in the test period: buy-and-hold −50.2%, 4h EMA crossover +10.4%, regime timing −8.4%, no-trade 0%.
* Neither strategy beats random entries in its own regime (test p = 0.71 and 0.33).
* Parameter grid:
  * Trend: 5.9% of 729 configurations positive on train, 21% on validation, rank correlation 0.04.
  * Mean reversion: 0 of 243 positive in either period.
* Walk-forward selection (trend): dev folds −16.3 bps vs the default's −24.5 (both negative), test folds −30.6 vs −28.3.
* Walk-forward selection (mean reversion): chose NO TRADE in every fold from 2020 on, because no configuration was positive in-sample.
* By regime: no regime with a consistent positive result. The research variants without the regime filter are negative in every period.
* The 10% drawdown limit would have stopped trading on 2021-10-19 and 2026-07-23 (trend), and on 2019-11-08, 2023-05-24 and 2025-04-06 (mean reversion).

**Decision (pre-registered rule): both strategies REJECT.** They fail every criterion
except the episode count. Neither advances to live-data paper trading as a candidate.

**Bugs found and fixed during the phase**:
* Trade-return arrays became `object` dtype when empty walk-forward folds were concatenated.
* `bars_held` counted the exit bar for open-price exits.
* The data package had never been linted, because ruff honours `.gitignore`. It was linted in a separate commit with no behaviour change.

**Statistical limitations**:
* Trend: 16.5 episodes a year, per-trade σ ≈ 102 bps. A +10 bps edge needs about 640 trades (about 31 years of signals) for 80% power.
* Costs are modelled, not observed historically, and fees are the assumed base tier.
* Regimes lag.
* 2018-2021 has exchange gaps (4.6% of bars blocked).
* 972 grid configurations, 13 variants and 3 benchmarks were evaluated. The deflated Sharpe accounts for the grid.
* The protocol's exit rules are textbook choices. Other exit designs were not explored, deliberately, to avoid fitting.
* The 4h EMA crossover benchmark was positive in all three periods, but it has only 53 trades in total and has now been seen on test. It is a hypothesis for new forward data only.

## Phase 6: Forward validation of the 4h EMA crossover (modified scope, started 2026-12-15)

**Scope (set by the owner).** Phase 6 is forward-validation research only:

* The only eligible strategy is the Phase 5 4h EMA crossover benchmark, frozen.
* Trend following and mean reversion stay rejected and are not run.
* Paper mode only: no credentials, no real orders, no leverage, no shorts.

**Delivered before the freeze**:
* `docs/FORWARD_PROTOCOL.md`: the frozen rule, data provenance, signal and paper ledgers, gates, benchmarks, metrics, minimum trade counts, evaluation rule, reporting schedule and invalidation rules. Written and committed before any forward observation.
* `forward/frozen.py`: the rule (`ema_state`, `state_on_15m`), and the fingerprint over its source, the paper execution, the gates, the evaluation code and every relevant config value.
* `forward/step.py`:
  * candle sync with revision, gap and staleness checks;
  * a decision row for every closed forward 4h bar;
  * simulated paper execution against the observed book, with the liquidity, risk and safety gates;
  * crash recovery.
* `forward/ledger.py` (append-only files), `forward/live.py` (public REST and WebSocket adapters, freeze) and `forward/report.py`.
* `risk/gate.py`: the paper risk gate. It applies the drawdown halt, daily loss limit and loss-streak cooldown. Exits are never blocked.
* New CLI commands: `forward-freeze`, `forward-step`, `forward-report`. New `forward:` config section.

**Tests**: 264 offline tests pass (12 new), and ruff and mypy strict are clean. The new tests cover:
* the fingerprint changing on any parameter change;
* the rule equal to a direct EMA calculation;
* no use of unclosed or pre-forward bars;
* idempotent runs;
* NO TRADE rows;
* a full paper round trip and the report;
* a late run rejected, then traded at the next timely bar;
* a liquidity veto;
* a fingerprint mismatch refused;
* the kill switch;
* crash recovery without a duplicate fill;
* a drawdown halt flattening the position and vetoing later entries.

**Live smoke test** (scratch ledger, discarded):
* 1,503 4h and 49 15m candles synced, with no gaps, revisions or rejected rows.
* Clock offset 6 ms.
* WebSocket: one 30 s session received 13,570 messages with no book gaps.
* The liquidity gate passed at 27.75 USDT.
* A second run appended nothing.

**Bug found by the smoke test.** `connected_at_end` was read after the session was stopped, so it was always false. It was replaced by `connected_at_check`. This was fixed before the freeze.

**Bug found by the first real run** (before the forward start). The 15m series was flagged `stale` before the forward window began, when no 15m bar is expected yet. The check is in fingerprinted code. The first freeze (04:20 UTC, commit 9473cac, fingerprint `e9d8fe76…`) was therefore **discarded** and the experiment re-frozen after the fix. At that point no forward bar had opened, and the discarded ledger held only warm-up candles and one monitoring run. A regression test was added.

**Assumptions**:
* 18 MXN/USDT.
* Warm-up of 1,500 4h bars.
* 60-minute execution delay limit.
* 90 s book observation per run.
* 1 bp latency (an assumption).
* The drawdown halt is permanent for the experiment.

**Expected power.** About 6.4 trades a year, so about 1.5 in 12 weeks. That makes 10 trades about 1.6 years away and 30 trades about 4.7 years away. The 12-week review is expected to be INCONCLUSIVE - EXTEND.

### Phase 6 operations: GitHub Actions infrastructure (2026-12-15, built and tested, NOT launched)

**Owner decision.** Run the frozen `forward-step` on GitHub Actions instead of a VPS or Claude scheduled tasks. The infrastructure is implemented and tested, but not launched.

**Delivered** (no change under `src/`, `config/` or `pyproject.toml`; the fingerprint is unchanged):
* `.github/workflows/forward-step.yml`: cron at :05 after each 4h close, concurrency control, alerts.
* `ops/forward_ci.py`: preflight, bounded retries, append-only verification, ops record and non-forced push.
* `ops/requirements-forward.lock`: exact runtime versions of the freeze environment.
* `docs/FORWARD_OPERATIONS.md`.
* `tests/test_forward_ci.py` (14 tests).
* Branches: `forward-ledger` (production ledger, at `40e69bb`, untouched) and `forward-ledger-test` (test ledger with the `TEST_LEDGER` marker).

**Tests on real GitHub-hosted runners:**
* 13 runs plus 1 cancelled run, covering every fault scenario; all behaved as designed. Details are in `docs/FORWARD_OPERATIONS.md` §7.
* 29 test-branch ledger commits were verified append-only, with 0 violations.
* Binance REST and the WebSocket work from the runners. The full 90 s book observation ran every time.
* Step time 97-103 s; job time about 2-2.5 min.
* Billable 0 ms, because the repository is public.

**Bug found and fixed before any GitHub run.** In the local rehearsal, the snapshot of the committed ledger was empty: `git ls-tree` does not accept the `HEAD:./dir` form. So the append-only rule compared against nothing; only the parse checks were active. It is fixed, and covered by a test against a real git repository. A new `rewrite` scenario confirms the rule now catches an edited committed record.

**Notes**:
* The repository is public, so the ledger and run logs are public.
* GitHub disables scheduled workflows in public repositories after 60 days without activity. The procedure is owner commits to `main` on about day 30 and day 60, plus an external heartbeat (`docs/FORWARD_OPERATIONS.md` §9).
* The official forward start is unchanged (2026-12-15 08:00 UTC). Decisions for bars that close before launch will be recorded late, with their true delay. No paper order can be backdated for them.

### Phase 6 operations: pre-launch audit (2026-12-15, verdict NOT READY TO LAUNCH, owner actions pending)

**Owner decision.** The repository stays **public**.

**Additions** (operations only; the fingerprint is unchanged):
* An optional external heartbeat (secret `FORWARD_HEARTBEAT_URL`).
* A weekly report catch-up when the Monday run is missed.
* Node 24 actions: `checkout@v5`, `setup-python@v6`, `upload-artifact@v6`.

**Re-tested on runners:**

| Scenario | Outcome |
|---|---|
| `report` | ok; both reports generated |
| `corrupt` (twice) | discarded, artifact kept, alert raised; the second run had no Node 20 warning |
| `normal` | ok |

**Verified:**
* Public visibility.
* Billable 0 ms.
* Fingerprint and commit pinned.
* The workflow is not on `main` and the switch variable is unset, so nothing can run in production.

**Still open, all owner actions** (the API refused ruleset writes from this session):
1. A ruleset on `forward-ledger` blocking deletion and force pushes. Required.
2. The heartbeat secret. Strongly recommended.
3. At launch: the variable `FORWARD_EXPERIMENT_ENABLED`, the workflow file on `main`, and enabling the workflow.

**Execution window.** It holds for a schedule lag of up to about 57 minutes. The real lag cannot be measured before launch, and it is recorded in every run.

### Phase 6 operations: final pre-launch validation (2026-12-15, no production run)

**Ruleset 29556394** on `forward-ledger` is verified active: Restrict deletions, Block force pushes, no bypass.

**Bugs found and fixed** (operations code only; the fingerprint is unchanged):
* The heartbeat success ping did not require a successful push.
* A leftover atomic-write `*.tmp` file could have been committed to the ledger.
* A missing heartbeat secret was not visible.

**Tests:**
* 298 offline tests plus 2 network tests pass.
* A 17-run isolated rehearsal, plus `tmpleft` and `pushfail` on runners in test mode, all behaved as designed.
* 0 append-only violations.

**Healthchecks.io:** the check's settings are UNVERIFIED (no API access). Details are in `docs/FORWARD_OPERATIONS.md` §11.


## Phase 7: read-only dashboard (2026-12-15, dashboard only; production not started)

**Delivered:** `cqdash/`, served with `python -m cqdash`.

* It has seven pages: Overview, Live Signals, Trade History with trade detail,
  Performance, Risk, System Health, and Data & Methods.
* It reads the production, test and snapshot ledgers through read-only git plumbing or
  plain directory reads.
* It computes every figure with the frozen report and backtest functions, so it is not a
  second source of truth.
* It adds no dependencies: standard library and vanilla JS only.
* It lives outside `src/`, so the frozen paths and the fingerprint are unchanged.
* Details are in `docs/DASHBOARD.md`.

**Record classes:** forward, test (by the `TEST_LEDGER` marker, not by provenance) and
historical reconstruction (in-sample, labelled, never shown as live). Open and closed
trades and signals without trades are kept separate. Unsupported figures (SHORT,
confidence, R multiples, heartbeat state) are N/A with the reason.

**Tests:** 321 offline tests pass: the 298 existing ones and 23 new in
`tests/test_cqdash.py`. They cover:
* parsing, invalid, duplicate and truncated rows, and the empty ledger;
* trade reconstruction and the P&L, win rate, PF, drawdown and period metrics;
* that the JS and Python metrics match;
* historical, forward and test classification;
* sanitising;
* the HTTP surface;
* read-only behaviour.

**State at delivery:** the production ledger holds no workflow run, so the experiment
shows as NOT STARTED and the forward figures are N/A. `FORWARD_EXPERIMENT_ENABLED`, the
workflows and `main` were not changed.

## Phase 6 launch: production forward experiment started (2026-12-15)

- **Approval.** The owner authorized the launch. The owner confirmed the prerequisites
  that could not be checked from the session: the Healthchecks settings, that the
  variable was absent before launch, and collaborator access.
- **Final test.** Final test-mode validation with driver `8be8683`: run 49640619757,
  status `ok`, test-ledger commit `3912107`.
- **Workflow on `main`.** `forward-step.yml` was added to `main` in `7cca862`,
  byte-identical (blob `2bd342a`). `[skip ci]` kept the old CI and Docker workflows from
  running, and no run of either was recorded.
- **First production run.** Run 49643462043 (`workflow_dispatch`, 20:46:25 UTC) finished
  `ok`:
  - fingerprint verified and frozen paths identical;
  - ledger commit `b4da3f7`, which is append-only against `c7de54b`;
  - 3 decisions recorded, all FLAT `no_trade`;
  - no fills, paper position flat;
  - paper mode only; no exchange order is possible;
  - heartbeat success ping sent.
- **Deviation.** The delayed start is recorded as D1 in `FORWARD_PROTOCOL.md` §12.
- **Next owner actions.**
  - Keep-alive commits to `main` with `[skip ci]` on about 2027-01-14 and 2027-02-13.
  - A weekly check: 42 runs per week, the alert issues, and the heartbeat.
