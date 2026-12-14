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
