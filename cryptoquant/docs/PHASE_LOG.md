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
