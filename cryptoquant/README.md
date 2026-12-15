# cryptoquant

Quantitative research and **paper-trading** system for BTC/USDT spot on Binance.

> **Status: Phase 6 (forward validation) running.** Phase 5 rejected both rule-based
> strategies; neither has a gross edge, and both lose about 23-28 bps per trade after costs
> (`docs/BACKTEST_RESULTS.md`). They stay rejected. Phase 6 runs only the frozen 4h EMA
> crossover benchmark on new forward data, in paper mode, under a pre-registered
> protocol (`docs/FORWARD_PROTOCOL.md`). About 1.5 trades are expected in 12 weeks, so the
> first review is expected to be inconclusive.
> Nothing in this project has demonstrated profitability, and nothing will be claimed
> without statistically credible out-of-sample and forward-test evidence.
>
> **Real-money trading is not implemented.** Even with every live flag set, the safety
> gate halts trading. See [docs/ARCHITECTURE.md §5](docs/ARCHITECTURE.md#5-safety-layers).

This is a self-contained Python project inside the `Trading-bot-` repository; it shares
nothing with the TypeScript Tradeboard app at the repository root.

## Documentation

| Doc | Content |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, conventions, safety layers, schema, validation method, phase plan |
| [docs/DATA.md](docs/DATA.md) | Data sources, formats, pitfalls found in real data, gaps, quality gate, live collector |
| [docs/LIQUIDITY.md](docs/LIQUIDITY.md) | Local order book, observed vs modelled liquidity, liquidity gate, cost accounting |
| [docs/BACKTEST_PROTOCOL.md](docs/BACKTEST_PROTOCOL.md) | Pre-registered Phase 5 method: periods, sealed test set, fills, costs, metrics, decision rule |
| [docs/BACKTEST_RESULTS.md](docs/BACKTEST_RESULTS.md) | Generated Phase 5 results: every period, variant, benchmark, cost level, regime and fold |
| [docs/FORWARD_PROTOCOL.md](docs/FORWARD_PROTOCOL.md) | Pre-registered Phase 6 forward validation: frozen strategy, ledgers, gates, benchmarks, evaluation rule, schedule |
| [docs/FORWARD_OPERATIONS.md](docs/FORWARD_OPERATIONS.md) | Running the frozen forward step on GitHub Actions: ledger branch, integrity checks, failure handling, tests, cost, launch steps |
| [docs/FORWARD_REPORT.md](docs/FORWARD_REPORT.md) | Generated forward-validation report (paper only; not evidence of profitability) |
| [docs/DASHBOARD.md](docs/DASHBOARD.md) | Read-only dashboard: startup, architecture, data mapping, metric definitions, limitations, sync |
| [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) | Data/capital/cost limitations and critique of the strategy hypothesis |
| [docs/PHASE_LOG.md](docs/PHASE_LOG.md) | What each phase delivered, test results, assumptions, open issues |

## Requirements

* Python 3.12+ (developed on 3.13)
* No exchange account or API key for paper trading.

## Installation

```bash
cd cryptoquant
python -m venv .venv
source .venv/bin/activate
pip install -e ".[ml,dashboard,dev]"
cp .env.example .env
```

## Configuration

* `config/default.yaml`: every tunable parameter. All thresholds are research hypotheses.
  Unknown keys are errors.
* `CQ_CONFIG_OVERRIDE=path.yaml`: deep-merged over the defaults for local experiments.
* `.env` / environment: execution flags and secrets **only**. Secrets or mode flags in
  YAML are rejected at startup.
* `CQ_DATA_DIR`: where the database, logs, models and kill switch live (default `./data`).

Things you can't configure (validation fails): leverage ≠ 1, shorting, averaging down,
martingale, sizing up to meet exchange minimums, risk per trade above 2%.

## Commands

```bash
cryptoquant safety-status                 # exit 0 = trading allowed (paper), 2 = halted
cryptoquant init-db                       # create tables (idempotent)
cryptoquant show-config                   # effective config, secrets masked
cryptoquant kill --reason "why"           # persistent emergency stop
cryptoquant release-kill --i-have-reviewed-the-cause

# Market data (public endpoints, no account needed)
cryptoquant market-info                                   # live filters, spread, depth, USDT/MXN
cryptoquant backfill --since 2017-08-01 --timeframes 4h 1h 15m
cryptoquant backfill --since 2024-01-01 --timeframes 5m 1m
cryptoquant backfill-flow --since 2026-12-01 --until 2026-12-03   # taker flow from trade archives
cryptoquant verify-data --since 2024-01-01               # cross-checks + descriptive stats
cryptoquant quality-report                                # exit 0 = data fit for a decision
cryptoquant collect                                       # live collector (Ctrl-C to stop)
cryptoquant collect --duration-seconds 600

# Indicators, regimes, strategies (local database only)
cryptoquant signals --since 2024-01-01        # regime and signal counts + latest bar explained
cryptoquant lookahead-check --since 2018-01-01 --cuts 12   # exit 2 if anything uses future data

# Order book and liquidity (live, public data)
cryptoquant orderbook-validate --checks 8      # local book vs fresh Binance snapshots
cryptoquant liquidity-check --seconds 60 --notional 25 10000   # gate verdicts; exit 2 on veto
cryptoquant liquidity-report --since 2026-12-15  # rejection rates/examples from stored checks

# Backtesting (docs/BACKTEST_PROTOCOL.md; local database only)
cryptoquant backtest --scope dev                # train + validation, grid, walk-forward
cryptoquant backtest --scope test --unseal-test # the sealed test set: refused after the first access
cryptoquant backtest-report                     # writes docs/BACKTEST_RESULTS.md

# Forward validation (docs/FORWARD_PROTOCOL.md; paper only, public data)
cryptoquant forward-freeze    # once: commit + fingerprint + forward start -> forward_ledger/
cryptoquant forward-step      # every 4h after the close: candles, decisions, paper orders
cryptoquant forward-report    # writes docs/FORWARD_REPORT.md
```

Network hosts needed: `data-api.binance.vision`, `data-stream.binance.vision`,
`data.binance.vision`. A full backfill (15m/1h/4h since 2017, 1m/5m since 2024) takes
about 10 minutes and roughly 0.5 GB of disk.

## Tests and checks

```bash
pytest                    # unit tests (network tests deselected)
pytest -m network         # tests that hit live provider APIs (Phase 2+)
ruff check src tests
mypy
```

## Safety summary

* `PAPER_TRADING=true`, `LIVE_TRADING_ENABLED=false` by default.
* Paper mode never needs or uses credentials; setting them only produces a warning.
* Ambiguous flags halt trading. Malformed boolean values stop the program from starting.
* Kill switch persists across restarts and needs an explicit acknowledgement to release.
* Never request withdrawal permission on any API key. This code has no withdrawal path.
