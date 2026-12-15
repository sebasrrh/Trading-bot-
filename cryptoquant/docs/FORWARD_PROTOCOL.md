# Phase 6 - Forward validation protocol (pre-registered)

Status: **written and committed before the freeze and before any forward observation.**
Nothing in this protocol may be changed after the freeze except by starting a new,
separately numbered experiment (section 11).

This is a research experiment, not a trading deployment. Every order is simulated. No
exchange credential is read, no order endpoint exists in the code, and
`LIVE_TRADING_ENABLED` stays `false`. A positive result at any point is **not** a
claim of profitability (section 8).

## 1. Scope

| | |
|---|---|
| Strategy | 4h EMA crossover benchmark from Phase 5 (`ema_4h_crossover`), the only eligible strategy |
| Market | Binance spot BTC/USDT, long or flat only; no leverage, no shorts, no averaging down |
| Mode | Paper only (`PAPER_TRADING=true`, `LIVE_TRADING_ENABLED=false`) |
| Excluded | Trend-following and mean-reversion strategies: **rejected in Phase 5, not run** |
| Initial capital | 500 MXN = 27.78 USDT at the configured 18 MXN/USDT |

## 2. The frozen strategy

**Rule.** At the close of every 4h bar, compute the EMA-50 and EMA-200 of the 4h
closes. If EMA-50 > EMA-200, the target position is LONG (all available equity);
otherwise it is FLAT. Only closed bars are used. A change of target is executed at
the next opportunity after the close; there is no stop, take-profit, trailing stop or
time stop.

This is the Phase 5 benchmark state `h4_ema_fast > h4_ema_slow`, with NaN counted as
flat. The code is `forward/frozen.py::ema_state`. A unit test checks it against a
direct EMA calculation.

**Parameters** (`config/default.yaml`): `indicators.ema_fast = 50`,
`indicators.ema_slow = 200`, timeframe 4h.

**Freeze record.** `cryptoquant forward-freeze` writes `forward_ledger/freeze.json`
once. It holds:

- `git_commit`: the commit of the frozen code. The command refuses to run if
  `src/` or `config/` has uncommitted changes.
- `code_sha256`: SHA-256 over the source code of every object listed in
  `forward/frozen.py::fingerprinted()`, in three groups:
  - **Signal rule and its pricing**: `ema_state`, `state_on_15m`, `indicators.core.ema`,
    `compute_indicators`, `candles_to_frame`, `benchmark_states`, `simulate_state`,
    `FillCosts`, `_equity_curve`, `_floor_qty`, `modelled_side_cost`, `stressed`.
  - **Paper execution and the gates**: `ForwardStep`, `PaperState`, `apply_fill`,
    `PaperRiskGate`, `LiquidityGate`, and the book-walk module `microstructure.impact`.
  - **Evaluation rule and metrics**: the report's `build`, `paper_result`, `_completed`,
    `_costs`, `_accuracy`, `evaluate`, and `trade_stats`, `equity_stats`,
    `episode_bootstrap`.
- `config_sha256`: SHA-256 over every configuration value the experiment depends on.
  That covers strategy, indicators, costs, risk, liquidity, forward settings, sizing,
  market and evaluation settings.
- `fingerprint`: the hash of both.
- `strategy_version`: `forward-1`.
- `forward_start_ms`.
- `warmup_start_ms`.
- `frozen_at_ms`.

**Enforcement.** Every `forward-step` recomputes the fingerprint and refuses to run on
any difference; the refusal is written to `runs.jsonl`. Changing code or a parameter
therefore cannot happen silently: it stops the experiment.

## 3. Data: forward vs historical

- **Forward start** = the first 4h bar opening after the freeze time (UTC). The
  freeze is on 2026-12-15, so forward observations begin after 2026-12-14, as
  required. The first decision is at the close of the first forward bar.
- **Warm-up.** The 1,500 4h bars before the forward start are stored with
  `provenance=warmup`. They are used **only** to initialise the EMAs, and no decision
  is evaluated on them. After 1,500 bars the EMA-200's seed keeps a weight of
  (199/201)^1500, about 3e-7, so the forward states do not depend on where the warm-up
  begins.
- **Forward candles.** Every forward 4h and 15m candle is stored with
  `provenance=forward` in `forward_ledger/candles_*.csv`. Every forward statistic is
  computed from these rows only.
- **No overlap with the backtest.** The Phase 5 test period ended 2026-12-15 00:00 UTC
  and the forward window starts after the freeze. Phase 5 numbers appear in reports
  only as a labelled historical reference and never enter a forward statistic.
- **Revisions.** Each run re-fetches the last 6 bars and compares them with the stored
  rows. A difference is recorded as a `candle_revision` event. Stored rows and recorded
  decisions are never rewritten.

## 4. Two ledgers

### 4.1 Signal ledger (the frozen rule, modelled costs)

This is the trade list the frozen rule produces on the forward candles, priced with the
Phase 5 cost model:

- **Entry and exit.** Both are filled at the open of the first 15m bar after the 4h
  close.
- **Cost per side.** Each side pays 10 bps taker fee, plus 0.5 bps half spread, 0.5 bps
  impact and 1 bp latency slippage, which together move the price 2 bps adversely.
  That is 12 bps per side and 24 bps per round trip. Each component is counted exactly
  once (Phase 4 `SideCost`).
- **Size and lots.** The trade uses all equity, floored to the 0.00001 BTC lot step.
  Orders under the 5 USDT minimum notional are skipped.

The signal ledger is rebuilt from the stored candles by the same `simulate_state` used
in Phase 5. It does not depend on this process being online.

### 4.2 Paper ledger (simulated execution, observed book)

This is what a paper account actually does when `forward-step` runs:

1. **Timing.** A run is scheduled a few minutes after each 4h close. If the latest
   decision's target differs from the paper position, a paper order is attempted.
2. **Delay limit.** If the run is more than `max_execution_delay_minutes` (60) after
   that decision, the order is **rejected** with `no_run_within_delay`. It is retried at
   the next 4h decision while the target persists. This prevents trading on stale
   signals.
3. **Order book.** The live order book is observed for `observe_seconds` (90 s) over
   the public WebSocket, and the Phase 4 liquidity gate is asked about the order size.
   A veto rejects an entry, and defers an exit to the next run.
4. **Fill price.** The fill is the gate's book-walk average price for the order size,
   which includes the observed spread and depth. It is then moved 1 bp adversely for
   latency, and a 10 bps taker fee is charged on notional. The book's own impact and
   spread replace the modelled 0.5 + 0.5 bps. No fill can be better than the observed
   book.
5. **Safety and sizing.** The order passes the risk gate (section 5) and `OrderGuard`,
   which requires PAPER mode and no kill switch. It uses the same lot step and minimum
   notional as the signal ledger.

The paper ledger is written to `fills.jsonl`. Filled orders and rejected orders are
both recorded, with their reasons. `paper_state.json` is saved atomically after the
fills, and a fill that was appended but not applied (a crash) is recovered on the next
run without being duplicated.

**Known limits of the simulation:**

- The book is observed only during runs: about 90 s every 4 h.
- Queue position, partial fills and hidden liquidity are not modelled.
- The 1 bp latency is an assumption, not a measurement.

The execution-accuracy section of the report measures the gap between the two ledgers
(section 6).

## 5. Gates (preserved, unchanged)

| Gate | Effect in this experiment |
|---|---|
| Safety (`evaluate_safety`, `OrderGuard`) | Anything but PAPER mode, or an engaged kill switch, rejects every paper order (`safety_not_paper`). Decisions are still recorded. |
| Liquidity (Phase 4 `LiquidityGate`, all thresholds as configured) | A veto rejects an entry, or defers an exit. The reasons are recorded. |
| Risk: max drawdown 10% | When paper equity falls 10% from its peak: the position is flattened (`forced_by=drawdown_halt`) and all later entries are vetoed. **The halt is permanent for this experiment.** The signal ledger continues observationally. |
| Risk: daily loss 2% | Entries are vetoed for the rest of the UTC day. |
| Risk: 4 consecutive losses | Entries are vetoed for 240 minutes. |
| Risk: exposure 100%, one position, leverage 1, no shorts | Enforced by sizing and by the config invariants. |
| Exits | Never blocked by the risk gate. |

Some risk checks need a stop distance, so they cannot apply to a rule without a stop.
They are reported as not applicable in `freeze.json` rather than approximated:

- `risk_per_trade_pct`
- `min_reward_to_risk`
- `abnormal_loss_r_multiple`
- trailing stop

Adding them would change the frozen strategy.

## 6. What is recorded

- **`decisions.jsonl`.** One row per closed forward 4h bar: EMA values, state and action
  (`enter`, `hold_long`, `exit`, `no_trade`). It also records when the decision was
  recorded and how late. Every NO TRADE bar is a row.
- **`fills.jsonl`.** Every paper order attempt, filled or rejected, with:
  - the reasons;
  - the decision time, execution time and delay;
  - the book mid, book-walk price, half spread, impact, latency, fill price and fee.
- **`runs.jsonl`.** One row per run:
  - the fingerprint and safety mode;
  - candles appended, revisions, gaps and staleness, separately for 4h and 15m;
  - REST rows rejected by validation, and the clock offset to the exchange;
  - WebSocket statistics: connections, messages, invalid messages, connected at check,
    book events, sequence gaps, corruptions and resyncs;
  - the liquidity verdict, and the paper position and equity.
- **`events.jsonl`.** Revisions, gaps, stale data, drawdown halts and state recoveries.

The ledger files are append-only and committed to git after each run, so the git
history is the audit trail.

## 7. Benchmarks and metrics

All series cover **the same forward window**, from the forward start to the last
stored 15m bar. They use the same initial equity, lot step and minimum notional:

- **Signal ledger**: section 4.1.
- **Paper ledger**: section 4.2.
- **BTC buy-and-hold**: long for the whole window. It buys at the open of the second
  15m bar of the window (the first decision point) and is marked at the last close.
  It pays the same modelled entry and exit costs.
- **No-trade baseline**: flat, with 0% return, 0 drawdown and 0 costs.

Each series is reported with these metrics, using the Phase 5 metric code:

- net return;
- maximum drawdown;
- Sharpe and Sortino, annualised from daily returns;
- profit factor;
- expectancy, as mean net bps per trade;
- trade count, with completed trades shown separately;
- exposure;
- total costs in quote;
- for the trade ledgers, the episode-bootstrap 95% CI of mean net per trade.

An open position is shown marked at the last close and is not counted as a completed
trade.

The report also covers:

- **Execution accuracy.** For each paper fill:
  - the model fill price, which is the 15m open at the decision time ± 2 bps;
  - the paper fill price;
  - the adverse difference between them in bps, and the execution delay.

  It also counts rejected orders by reason.
- **Data quality and reliability.** It reports:
  - decision coverage: the share of decisions that had a run within the delay limit;
  - WebSocket reconnects, errors, invalid messages, book gaps and corruptions;
  - liquidity veto counts and reasons;
  - candle gaps, revisions and stale runs;
  - REST rejected rows, and the maximum clock offset.

## 8. Minimum evidence and the evaluation rule

**Independent trade** = a completed signal-ledger trade, grouped into episodes with the
Phase 5 rule (`episode_gap_bars`). The count of independent trades is the minimum of
completed trades and episodes.

**Expected sample size.** Phase 5 history gives about 6.4 crossover trades per year (53
trades over 8.3 years of train, validation and test). This is a property of the frozen
rule, not a forecast. It means:

- 12 weeks is expected to give about **1.5** trades;
- 10 trades take about 1.6 years;
- 30 trades take about 4.7 years.

The 12-week review is therefore expected to be **inconclusive**, and that outcome is
stated in advance.

**Rule** (mechanical, `forward/report.py::evaluate`):

| Condition at a review | Verdict |
|---|---|
| fewer than 12 weeks observed | IN PROGRESS |
| ≥ 12 weeks and < 10 independent completed trades | INCONCLUSIVE - EXTEND by 12 weeks |
| 10 to 29 independent completed trades | PRELIMINARY - EXTEND: descriptive only |
| ≥ 30 trades, CI95 lower bound of mean net per trade > 0, net return > 0 and > buy-and-hold | CONSISTENT WITH AN EDGE (NOT PROOF) |
| ≥ 30 trades, otherwise | NO EDGE DEMONSTRATED |

The extension continues in 12-week blocks; no conclusion is forced by a deadline.

Even the strongest verdict is not proof of profitability. It does not enable live
trading or any capital deployment: those require the owner's explicit approval.

Other rules:

- **No early stopping on good results.** A run of winning weeks changes nothing.
- **No tuning at reviews.** Reviews do not adjust the strategy.
- **Divergence between the ledgers.** A material divergence between the paper and
  signal ledgers is reported as an execution-model finding, not explained away.
- **Short windows.** Sharpe and Sortino over a few weeks are statistically
  meaningless. They are shown because the protocol requires them, with that caveat.

## 9. Reporting schedule

| When | What |
|---|---|
| Every run (each 4h close, about +5 min) | `runs.jsonl` row; ledger committed |
| Weekly (Mondays, UTC) | `cryptoquant forward-report` regenerates `docs/FORWARD_REPORT.md` |
| Week 4, week 8 | Interim review: data quality, coverage, execution accuracy; no performance conclusion |
| Week 12 (≈ forward start + 84 days) | First formal review under section 8; expected verdict INCONCLUSIVE - EXTEND |
| Every 12 weeks after that | Further reviews until ≥ 30 trades or the owner stops the experiment |
| Completion | Full forward-validation report |

## 10. Operation

```bash
cryptoquant forward-freeze      # once; writes forward_ledger/freeze.json
```

```bash
cryptoquant forward-step        # every 4h, a few minutes after the close
```

```bash
cryptoquant forward-report      # writes docs/FORWARD_REPORT.md and forward_ledger/report.json
```

`forward-step` is idempotent: a repeated or overlapping run appends no duplicate
candles, decisions or fills.

**Missed runs.** A missed run never corrupts the signal ledger, because decisions are
rebuilt from candles. It does show up in the paper ledger as `no_run_within_delay`
rejections, and in the coverage figure.

## 11. Invalidation and changes

- **Fingerprint mismatch.** Runs are refused until the original code and configuration
  are restored.
- **Any intentional change** to the strategy, costs, gates or evaluation needs a new
  experiment:
  - a new `strategy_version`;
  - a new freeze, in a new ledger directory;
  - a new forward start.

  Forward data from one experiment is never reused as "new" data for another.
- **Bug fixes** are allowed only in code outside the fingerprint: the network adapters
  (`forward/live.py`), ledger I/O, the monitoring summary and report rendering. Each must
  be recorded in `docs/PHASE_LOG.md`, together with what it could have affected. A fix
  inside the fingerprint is a new experiment, by construction.
- **Ledger rows** are never edited or deleted.

## 12. Deviations

Any deviation is listed here with its date and impact.

**D1 (2026-12-15). Delayed operational start.**

- The forward start stays 2026-12-15 08:00 UTC. The frozen code (commit `b5e4af5`), the
  configuration and the fingerprint `0d54faed…5fe9` are unchanged. The production
  preflight verified the fingerprint and the frozen paths.
- **Launch sequence (all UTC, 2026-12-15).**
  - 20:32: final test-mode validation on `forward-ledger-test`, run 49640619757: `ok`.
  - 20:36:44: the validated workflow (blob `2bd342a`) was added to `main` in commit
    `7cca862`.
  - About 20:43–20:44: the owner set `FORWARD_EXPERIMENT_ENABLED=true`.
  - 20:46:25: the first production run was dispatched manually (`workflow_dispatch`,
    GitHub Actions run 49643462043). Its step started at 20:47:09.
  - 20:48:50: the run committed the ledger as `b4da3f7`, with status `ok` and a
    successful heartbeat ping.
- **Launch timing and prices.** The launch was not timed by price. The owner decided to
  launch after the pre-launch audit, which had already reported the 12:00 and 16:00 UTC
  decisions as FLAT, about 15% from a crossover. That state made no paper order due
  whenever the launch happened, so the launch time could not select a trade.
- **Late decisions.**
  - The decisions for the 4h closes at 12:00 and 16:00 UTC were recorded at 20:47:10,
    527.2 and 287.2 minutes after their closes, which is outside the 60-minute window.
  - The 20:00 UTC decision was recorded 47.2 minutes after its close, within the window.
  - All three were FLAT (`no_trade`), equal to the flat paper position. No paper order
    was due or lost, and the paper position stayed flat.
- **Impact.**
  - The signal ledger and the §8 evaluation are unaffected: they are rebuilt from
    candles from the forward start, and the 12-week clock runs from the forward start.
  - Decision coverage is reduced by 2 decisions (12:00 and 16:00).
  - No decision was backfilled, re-timed or excluded.
