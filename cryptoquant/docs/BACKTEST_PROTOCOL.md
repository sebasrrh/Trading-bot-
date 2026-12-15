# Phase 5 evaluation protocol (pre-registered)

This file was written and committed **before any strategy return was computed**. Phase 3
recorded only signal counts and condition pass rates, never returns. Anything changed after
results were seen is listed in section 9 with the reason, and counts as an additional trial.

## 1. Question

Does either rule-based strategy (`mtf_trend_momentum_orderflow`, `mean_reversion`) have a
statistically credible, economically viable edge on BTC/USDT spot, long only, after
realistic costs? The two are evaluated separately and never combined.

## 2. Data and periods

* Binance BTC/USDT 15m/1h/4h candles stored in Phase 2 (exchange data, gaps not filled).
  Decision timeframe 15m. 1m data exists only from 2024 and is not used for fills.
* The indicator warm-up (one year of 4h bars for the volatility percentile) makes
  2018-09-01 the first evaluable date.

| Period | From (UTC) | To (UTC, exclusive) | Use |
|---|---|---|---|
| train | 2018-09-01 | 2023-01-01 | exploration, sensitivity grid, ablations |
| validation | 2023-01-01 | 2025-01-01 | confirmation of conclusions from train |
| **test (sealed)** | 2025-01-01 | 2026-12-15 | evaluated **once**, with the configurations fixed below |

Indicators are computed on all data up to each bar (they are causal; truncation tests passed in
Phase 3), so every period starts fully warmed up. Each period is simulated separately with
fresh equity, and any position still open at the period end is closed at the last close
with market costs.

**Seal.** The backtester refuses any run that touches the test window unless the caller
passes an explicit unseal flag. Every unsealed run is written to the `holdout_access`
table with the configuration hashes evaluated. The final report shows that ledger.

## 3. Trade simulation

* Long only, spot, one position at a time, no leverage, no pyramiding, no averaging down,
  no martingale. SHORT signals are not simulated.
* Signal on the close of bar *t* → market buy at the **open of bar t+1**. Nothing from bar t+1
  or later is used to decide.
* Stop-loss: entry reference price − `stop_atr` × ATR(14, 15m) of the signal bar.
  * The stop is checked from the entry bar onward.
  * If a bar opens below the stop (gap), the fill is at that open, not at the stop.
  * It is a stop-market sell, so market costs apply.
* Take-profit (trend only): entry reference + `reward_risk` × stop distance, as a resting limit sell.
  * It fills only if the bar's high is **strictly above** the limit, because touching is not enough given queue priority.
  * The fill is at the limit price. Costs are the fee only, with no spread, impact or latency (the price is guaranteed by the limit).
* **Same-bar ambiguity**: if a bar reaches both the stop and the take-profit, the **stop is
  assumed first** (pessimistic). The number of such bars is reported.
* Mean-reversion target: when a bar *closes* at or above its Bollinger middle band (SMA-20), the position is sold at market at the next open.
* Time stop: after `max_hold_bars` bars in the position, market sell at the next open.
* Sizing (portfolio results):
  * Notional = min(equity × `max_exposure_pct`, equity × `risk_per_trade_pct` / stop distance %), with stop distance % = stop distance / entry reference price.
  * The quantity is rounded down to the 0.00001 BTC step, and the trade is skipped (and counted) if the notional is below the 5 USDT minimum.
  * Starting equity is 500 MXN converted at the configured `mxn_per_quote`.
* Trade-level statistics use each trade's **net return on its own notional**, so they do not
  depend on sizing.
* Phase 7 risk-manager overlays (daily loss limit, consecutive-loss cooldown, drawdown kill
  switch) are **not** applied: this phase measures the raw strategy. The report states the date on which the 10% drawdown limit would have halted trading.

## 4. Pre-registered exit rules (hypotheses, not fitted)

| Strategy | stop_atr | take-profit | target | max_hold_bars |
|---|---|---|---|---|
| trend | 2.0 | 2.0 R (4 ATR) | none | 96 (24h) |
| mean reversion | 2.0 | none | close ≥ Bollinger mid | 32 (8h) |

Entry parameters are the Phase 3 defaults in `config/default.yaml`.

## 5. Costs (per fill, in bps of notional, measured from the reference price)

| Component | Market order (entry, stop, time, target, forced exit) | Resting limit (take-profit) | Basis |
|---|---|---|---|
| fee | 10 (taker) | 10 (maker = taker at base tier) | assumed: base tier, no BNB discount |
| half spread | 0.5 | 0 | modelled. The observed value is about 0.001; historical books don't exist |
| impact | 0.5 | 0 | modelled. Our size is about 0.001% of 10-bps depth |
| latency | 1.0 | 0 | assumed. Not measured yet (Phase 7) |
| **total** | **12.0** | **10.0** | |

* Spread, impact and latency move the **fill price**. The fee is charged once on the fill
  notional. No component appears in both places (the Phase 4 `SideCost` type enforces one of each).
* Gap fills at a bar open are already a worse price. No extra slippage is added beyond the
  market-order components.
* Market round trip: 24 bps. Stops whose fill has to move past the stop level are covered by the gap rule.
* **Sensitivity**: fee × {0, 1, 1.5, 2} × slippage (spread + impact + latency) × {0, 1, 2, 4}.
  The (0, 0) case is the gross result.

## 6. Metrics

Per strategy, variant and period:
* Trade-level: number of trades, **independent episodes** (trades whose entry comes less than 96 bars (24h) after the previous exit belong to the same episode), net and gross mean return per trade (bps), median, win rate, average win and loss, profit factor, expectancy, best and worst trade, exit-reason counts, same-bar-ambiguous count.
* Portfolio (daily marked equity): net return, CAGR (only for periods of at least one year and flagged when there are fewer than 30 episodes), max drawdown and its duration, Sharpe and Sortino (daily, √365, zero-return days included), exposure (share of time in a position), turnover (traded notional / mean equity, annualised), and the date of the first 10% drawdown.

Uncertainty:
* **Episode bootstrap** (10,000 resamples of whole episodes, seed 42): 95% CI of the mean
  net trade return, and the one-sided p-value for mean > 0.
* **Stationary block bootstrap** of daily returns (mean block 10 days): 95% CI for Sharpe.
* **Probabilistic Sharpe ratio** vs 0, and the **deflated Sharpe ratio** using the number of
  configurations tried in the grid.
* **Random-entry null**: 1,000 simulations entering at random bars that satisfy the
  strategy's regime condition and are not data-blocked, with the same exits and the same number of entries.
  * p = share of simulations with a mean net trade return ≥ the strategy's.

## 7. Comparisons

Trend variants (same exits):
* T0 full.
* T1 without `orderflow`.
* T2 without `relvol`.
* T3 without both volume and flow conditions.
* T4 without `trigger`.
* T5 regime + `h1_trend` only.
* T6 random entries in the allowed regimes (the null in section 6).
* Research only: T0 without the regime condition (to measure performance by regime).

Mean-reversion variants (same exits):
* M0 full.
* M1 without `volume`.
* M2 without `vwap_deviation`.
* M3 regime + `rsi` only.
* M4 regime + `bollinger` only.
* M6 random entries in the allowed regime.
* Research only: M0 without the regime condition.

Benchmarks:
* No trade (0).
* Buy-and-hold BTC: one market buy at the period start, one market sell at the end.
* 4h EMA-50/200 long-only crossover: in while fast > slow, market orders.
* Regime timing: long while the 4h regime is bullish, market orders.

## 8. Robustness, walk-forward and decision rule

**Parameter grid** (train and validation only; the test set is never used for selection):
* trend: `rsi_min` {45, 50, 55} × `relvol_min` {1.0, 1.2, 1.5} × `taker_buy_ratio_min` {0.50, 0.52, 0.55} × `stop_atr` {1.5, 2, 3} × `reward_risk` {1.5, 2, 3} × `max_hold_bars` {48, 96, 192}. That is 729 configurations.
* mean reversion: `rsi_max` {25, 30, 35} × `vwap_dev_atr_min` {1.0, 1.5, 2.0} × `relvol_min` {0.8, 1.0, 1.2} × `stop_atr` {1.5, 2, 3} × `max_hold_bars` {16, 32, 64}. That is 243 configurations.
* Reported: the share of configurations with positive net expectancy in train and in validation, the marginal effect of each parameter, and the rank correlation of configuration performance between train and validation (does in-sample ranking predict out-of-sample?).

**Walk-forward**:
* 6-month folds from 2019-07 (dev folds up to 2024-12; test folds 2025-01 to 2026-12).
* Before each fold, choose the grid configuration with the best net mean trade return on all earlier data (expanding window). The choice requires at least 20 trades whose exits fall before the fold start.
* If no configuration is positive, the fold is **NO TRADE**.
* Results are compared with the fixed default configuration on the same folds.
* The procedure is fixed here and uses only past data, so running it through the test folds is part of the single test evaluation.

**Test evaluation**: exactly one unsealed run, producing for each strategy:
* T0 or M0 at all cost levels.
* All variants and benchmarks.
* The random null.
* The walk-forward test folds.

**Decision rule** (test set, default configuration, base costs):
* **ADVANCE**, a candidate for live-data paper trading, requires all of:
  1. Mean net trade return > 0, with an episode-bootstrap one-sided p < 0.05.
  2. At least 30 independent episodes in the test period.
  3. Mean net trade return still > 0 at fee × 1.5 and slippage × 2.
  4. Mean net trade return > 0 in both train and validation.
  5. Better than the random-entry null, with p < 0.05.
  6. Concatenated walk-forward out-of-sample folds (dev + test) net positive.
* **INCONCLUSIVE**: positive on test but failing any of 1, 2 or 5. It may be observed in paper
  trading only as an unproven research hypothesis, and no claim of edge is made.
* **REJECT**: test mean net trade return ≤ 0 at base costs, or ≤ 0 in both validation and test.

## 9. Deviations after results were seen

**No change** was made to periods, exits, costs, parameters, variants, grid or decision rule
after any result was seen. Commit history: the protocol (`8e966cc`) came before the
backtester; the backtester was committed (`97823dc`) after the dev run and **before** the test
set was unsealed. The test set was evaluated exactly once (`holdout_access`: one row,
2026-12-15T03:53Z).

Implementation details the protocol did not spell out, and how they were settled:

1. **Deflated Sharpe on the test set** uses the number of grid configurations and the
   dispersion of their daily Sharpe ratios measured on **train**. The grid itself was not
   scored on the test set.
2. **INCONCLUSIVE** covers any result that is positive on test but fails any criterion
   (the protocol listed 1, 2 and 5 explicitly). This made no difference: both strategies are
   REJECT.
3. **Criterion 6** uses the trade-weighted mean net return of all walk-forward
   out-of-sample trades (dev folds plus test folds).
4. In the dev scope the candles are cut at the start of the test period **before** any
   indicator is computed. A test checks that dev results are identical with and without the
   later data.
5. After the test run, a pooled power calculation (section *Statistical limitations* in
   the phase log) re-used the trades of the same default configurations on all three
   periods. No other configuration was evaluated on test data.
