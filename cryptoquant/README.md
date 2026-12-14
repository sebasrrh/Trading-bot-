# cryptoquant

Quantitative research and **paper-trading** system for BTC/USDT spot on Binance.

> **Status: Phase 1 of 10 (foundation).** No market data collection, strategy or model
> exists yet. Nothing in this project has demonstrated profitability, and nothing will be
> claimed without statistically credible out-of-sample and forward-test evidence.
>
> **Real-money trading is not implemented.** Even with every live flag set, the safety
> gate halts trading. See [docs/ARCHITECTURE.md §5](docs/ARCHITECTURE.md#5-safety-layers).

This is a self-contained Python project inside the `Trading-bot-` repository; it shares
nothing with the TypeScript Tradeboard app at the repository root.

## Documentation

| Doc | Content |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, conventions, safety layers, schema, validation method, phase plan |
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
```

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
