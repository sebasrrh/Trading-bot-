# Research notes: limitations and hypothesis critique

Written before any strategy code. These are the problems the system has to overcome. If
the numbers below turn out to be wrong once real data is measured (Phase 2), this file is
updated; it is not a claim about results.

Figures marked **(verify)** are values I'm reasonably confident about but haven't checked
against the live API from this environment yet. Phase 2 replaces them with fetched values.

---

## 1. Data limitations

### 1.1 Network access in the development environment
*(Updated Phase 2.)* The development environment now allows Binance's market-data hosts
(`data-api.binance.vision`, `data-stream.binance.vision`, `data.binance.vision`).
CoinGecko, CoinGlass, CryptoPanic and FRED are still not reachable from it; they are
optional and not needed until their phases.

### 1.2 Binance geography and endpoints
* **Verified:** `api.binance.com` answered HTTP 451 ("restricted location") from the
  development environment. The documented market-data-only endpoints
  (`data-api.binance.vision`, `data-stream.binance.vision`) and the bulk archives
  (`data.binance.vision`, SHA-256 checksummed) work and need no account. They are the
  defaults. A full backfill from the archives takes about 10 minutes. See `docs/DATA.md`.
* Weight-based rate limits are enforced through CCXT's limiter plus our own backoff.

### 1.3 What history does and does not exist
| Data | Historical availability | Consequence |
|---|---|---|
| OHLCV 1m–4h | Full history (REST + archives) | Usable for backtests |
| Taker buy volume per candle | Included in Binance klines | Historical CVD **proxy** is available |
| Aggregated trades | Full history (archives) | Exact taker flow / CVD backtestable |
| Order book depth / imbalance | **Not available historically** from Binance | Cannot be backtested; must be collected forward |
| Funding rate (perps) | Long history (public futures API) **(verify)** | Usable as a feature |
| Open interest history | Public Binance endpoint limited to a recent window (~30 days) **(verify)**; longer history needs CoinGlass (plan-dependent) | Likely excluded from long backtests |
| Liquidations | Live stream only on Binance; history via paid providers | Forward-only unless a provider is available |
| News | CryptoPanic history depends on plan; LLM labels are not point-in-time (below) | Excluded from backtests |
| Macro (FRED) | Full, but revised | Use ALFRED vintages (`realtime_start`) only |

**Implication:** the ML model trained on history can only use features that exist in
history. Order-book features start as **execution filters** (spread, depth, slippage
gates on live data) and become model features only after enough forward data has been
collected to train and validate on it, probably months.

### 1.4 LLM news labels and lookahead
An LLM classifying a 2023 headline today already "knows" what happened after it. Its
sentiment labels on historical news are contaminated by hindsight and cannot be used to
evaluate a news signal historically. News will be evaluated **forward only**, with labels
produced at collection time and stored with that timestamp (`news.use_in_backtests: false`).

---

## 2. Capital and exchange-constraint limitations

Initial capital: 500 MXN ≈ **25.2 USDT** at the live Binance USDT/MXN mid of 19.82
(2026-12-14). The Phase 1 placeholder (18.0) overstated it by 10%. The collector now
refreshes the rate from Binance.

Verified BTC/USDT filters (exchangeInfo, 2026-12-14): min notional **5 USDT** (applies to
market orders too), quantity step and min qty **0.00001 BTC**, tick **0.01 USDT**, market
orders capped at ~226 BTC. The minimum order is ~20% of equity.

With risk per trade `r` and stop distance `s` (as a fraction of price), notional = `r·E / s`:

| Risk/trade | Risk (USDT) | Smallest stop (notional ≤ equity) | Largest stop (notional ≥ 5 USDT) |
|---|---|---|---|
| 0.5% | 0.126 | 0.50% | 2.52% |
| 1.0% | 0.252 | 1.00% | 5.04% |

* Stops tighter than the left column would need more than 100% exposure, so the size gets
  capped and the real risk is lower than planned. Stops wider than the right column are
  below the exchange minimum, so **NO TRADE** (we never size up to meet minimums).
* Quantity granularity matters at this size: one 0.00001 BTC step is worth `0.00001·P`.
  At the observed P ≈ 45,600 USDT that is 0.46 USDT, **1.8% of equity**, so rounding
  can change realized risk noticeably. Sizing rounds *down* and re-checks risk.
* Absolute P&L will be cents per trade. The value of this phase is validating the process,
  not the income.
* FX: the account is in MXN but trades are in USDT. P&L in MXN includes USD/MXN moves and
  USDT peg risk; both currencies are reported separately.

---

## 3. Cost hurdle versus volatility (the central quantitative problem)

* Binance spot base-tier fee: 0.10% maker and taker **(verify)**, i.e. ~**20 bps round trip**
  with taker execution, before spread and slippage. BTC/USDT spread is usually tiny (often
  around 1 tick), so fees dominate.
* Measured volatility, BTC/USDT close-to-close log returns, 2024-01-01 → 2026-12-14
  (returns across exchange gaps excluded):

  | Bar | σ | mean \|r\| | median \|r\| | p95 \|r\| | annualized | excess kurtosis |
  |---|---|---|---|---|---|---|
  | 15m | 26.1 bps | 16.7 | 10.9 | 50.8 | 48.8% | 20.0 |
  | 1h | 51.4 bps | 33.0 | 21.1 | 103.5 | 48.1% | 10.6 |
  | 4h | 101.3 bps | 67.1 | 43.6 | 213.5 | 47.4% | 6.8 |

  Last 90 days: 15m σ 30.5 bps, 4h σ 117.5 bps (≈55–57% annualized). The full history
  since 2017 is more volatile (15m σ 39 bps, ~73% annualized): the regime mix matters.
* Round-trip taker costs (~20 bps) are **~0.8σ of a 15m bar** and about **1.8× the median
  15m move**, versus ~0.2σ and ~0.46× the median move over 4h. Returns are strongly
  fat-tailed, so σ overstates the *typical* move: the median is the more sobering number.

**Implications:**
1. A 15m *signal* timeframe is fine, but the *holding horizon* has to be hours, not bars,
   for costs to be a small fraction of the expected move. Initial label horizon: 16 bars (4h).
2. Targets well below ~3× round-trip costs are not considered.
3. Maker-only entries would save little at base tier (same fee) and add adverse selection;
   limit orders are simulated honestly: filled only when price trades through, and
   classified maker/taker by how the fill actually happened.
4. Higher fee tiers or BNB fee discounts **(verify)** are configuration changes, not
   assumptions.

---

## 4. Critique of the primary hypothesis

*Multi-timeframe trend following + momentum confirmation + order-flow validation.*

| Element | Concern | Plan |
|---|---|---|
| 4h EMA 50/200 | Very slow: 200×4h ≈ 33 days. A regime filter, not a timing signal. Crossovers lag turning points by weeks. | Use as a regime state; measure how much it changes conditional returns. |
| RSI, MACD, EMA distances | All are smoothed transforms of past returns; highly collinear. Several together add apparent confirmation but little independent information. | Feature clustering; ML gets returns/vol-normalized momentum at several horizons; oscillators are kept only if they add out-of-sample value. |
| ADX | Lagging and not directional. | Kept as a trend-strength state; tested by ablation. |
| VWAP | Crypto trades 24/7, so the session anchor is arbitrary. | UTC-day anchored and rolling VWAP, both tested; choice documented. |
| Relative volume | Volume spikes coincide with volatility, so it may proxy for volatility rather than direction. | Test conditional on volatility. |
| Order flow (OBI/OFI) | Microstructure literature finds strong *contemporaneous* links between order-flow imbalance and price changes, with predictive power concentrated at very short horizons (seconds to minutes). At a 4h holding horizon the edge is likely small. | Primary role: execution timing and veto. Model feature only after forward validation. |
| Intraday momentum in BTC | Evidence for time-series momentum in crypto is stronger at daily-to-weekly horizons; intraday effects are smaller and easily consumed by a 20 bps round trip. | The no-trade and buy-and-hold benchmarks are serious competitors; expect the system to trade rarely. |
| Many confirmations | Each extra AND condition cuts the trade count; with few trades nothing is statistically detectable. | Track trade count per variant; prefer fewer, independent conditions. |

### Mean reversion
Run as a separate strategy with its own ledger and metrics. It's the opposite bet to trend
following, so combining their signals would mostly cancel. Compared side by side, by regime.

### 4.1 What Phase 3 measured on real data (counts only, no returns)

The rules are implemented with textbook parameters, fixed **before** looking at any
returns (strategy ids `mtf_trend_momentum_orderflow@1#…` and `mean_reversion@1#…` record
the exact parameter hash). Outcomes were deliberately not computed in Phase 3: judging
the rules belongs in the Phase 5 backtester, with chronological splits and a test period
that has not been looked at. Facts measured on 15m decision bars, 2018-09-01 to 2026-12-14
(290,271 bars):

| Fact | Value | Consequence |
|---|---|---|
| Regime mix | sideways 35%, weak bull 22%, weak bear 19%, high vol 9%, strong bull 8%, strong bear 6%, abnormal 1.1% | Trend LONG is allowed on ~30% of bars. |
| Trend LONG signal bars | 234 (≈ 28 a year; 129 breakout, 105 pullback) | Very selective. |
| Independent episodes (> 4h apart) | 168 (≈ 20 a year) | Far below the ~400 trades §5 needs; even a full backtest cannot show a small edge with t ≈ 2. |
| Mean-reversion LONG signal bars / episodes | 1,580 / 658 | More observations, but heavily clustered in time. |
| Bars blocked for exchange data gaps | 13,386 (4.6%), almost all before 2022 (the only later gap is 2023-03-24) | Older history is patchier; results from 2018-2021 rest on fewer usable bars. |
| corr(taker-buy share, same-window return) | 0.33 (1 bar and 4 bars) | Kline order flow is only partly a restatement of price direction, so the condition adds some information. Whether it is *predictive* is untested. |
| Correlated conditions | RSI~trigger 0.47, MACD~trigger 0.44, h1 momentum~RSI 0.36 | The nine conditions are not nine independent confirmations; ablation in Phase 5/6 should drop redundant ones. |

Weaknesses found while implementing:

* **Spread/slippage is not a historical condition.** Historical order books do not exist,
  so backtests charge modelled costs; the live order-book verdict (Phase 4) is applied
  only at decision time. Backtest and live therefore differ on this one check.
* **Regime labels lag.** EMA 200 on 4h spans 33 days; ADX is smoothed twice. A regime
  change is recognised days to weeks late.
* **The abnormal filter is narrow.** It looks only at the latest 1h bar and the current
  15m bar, so the next bars after a shock can be classified normally again.
* **Signals cluster.** Consecutive signal bars are one trading opportunity, not several;
  the backtester must not re-enter on every bar of an episode.

### 4.2 What Phase 5 measured (returns, net of costs)

Full tables: `docs/BACKTEST_RESULTS.md`. Method: `docs/BACKTEST_PROTOCOL.md`. Mean net return
per trade in bps (gross in brackets), train 2018-09 → 2022 / validation 2023-2024 /
**test 2025-01 → 2026-12-14**:

| | train | validation | test |
|---|---|---|---|
| Trend, default | −28.9 (−5.6) | −10.1 (+13.2) | **−28.3 (−5.0)** |
| Mean reversion, default | −27.4 (−3.5) | −27.2 (−3.3) | **−22.8 (+1.2)** |

* **Neither has a gross edge.** Even at zero cost, the means are within ±13 bps of zero
  and change sign between periods. The ~24 bps market round trip then makes both clearly
  negative. Halving costs would not change the conclusion.
* **Neither beats random entries** in its own allowed regime with the same exits
  (p = 0.64 / 0.23 / 0.71 for trend, 0.89 / 0.98 / 0.33 for mean reversion). The entry
  conditions add nothing measurable.
* **Order flow and volume.** Dropping the order-flow condition made the trend strategy
  3.8-6.5 bps worse in all three periods: consistent in sign but far inside the noise (CIs about
  ±20 bps). Dropping relative volume was worse in train, similar in validation and better in
  test. Dropping volume in mean reversion changed nothing. No evidence that either improves
  out-of-sample performance.
* **More indicators did not help.** The simple trend baseline (regime + 1h trend only)
  was the only trend variant with a positive gross mean in all three periods (+7.1 / +8.9 /
  +4.6 bps). But its 998 / 756 / 504
  trades fall into only 76 / 43 / 28 episodes, and it is still about 15-19 bps negative after costs.
* **Parameters do not generalise.**
  * Trend: 5.9% of the 729 grid configurations are positive on train and 21% on validation. The rank correlation between train and validation performance is **0.04**.
  * The best train configuration (+22.8 bps) made −3.4 bps on validation. Walk-forward selection was worse than the fixed default in the test folds (−30.6 vs −28.3 bps).
  * Mean reversion: **0 of 243** configurations are positive on train or on validation.
* **Benchmarks.** No-trade beat both strategies in every period. The slow 4h EMA-50/200
  crossover benchmark was positive in all three periods (+653% / +308% / +10% vs buy-and-hold
  +134% / +462% / −50%). However, it made only 32 / 9 / 12 trades, and its test Sharpe CI includes 0.
  It has now been seen on the test set, so it is a hypothesis for fresh forward data, not a
  validated candidate.

## 5. Statistical power (how long before anything can be claimed)

**Measured in Phase 5** (all three periods pooled, default configurations): the trend strategy
made 171 trades in 137 independent episodes (16.5 a year), with per-trade σ = 102 bps. Detecting a
true +10 bps edge with 80% power (one-sided 5%) needs about 640 trades, which is **about 31 years** of
its signals; a +20 bps edge needs about 160 trades (8 years). Mean reversion: 950 trades / 396 episodes,
σ = 88 bps, about 470 trades (4 years) for +10 bps. No backtest or paper period in this project
can make the trend strategy's sample conclusive on its own.

To show mean per-trade return μ is above zero at t ≈ 2 with per-trade standard deviation σ,
we need about n ≈ (2σ/μ)² trades. With σ = 100 bps and μ = 10 bps net, **n ≈ 400 trades**.
A selective strategy taking a few trades per week needs **one to two years** of forward
paper trading for that test. Backtests can reach n faster but suffer from multiple testing.

Mitigations:
* Count every configuration ever evaluated; report a deflated Sharpe ratio.
* Holdout accessed rarely, with every access recorded (`holdout_access`).
* Prefer strategies whose edge is visible across regimes and cost-stress levels over the
  highest backtest return.
* Use the probability calibration and per-prediction outcomes (many more observations than
  trades) as earlier evidence of model quality.

---

## 6. Other risks to the hypothesis

* **Regime non-stationarity:** BTC microstructure and participants change (ETFs, venue
  shifts, fee changes). Walk-forward and drift monitoring address this; nothing removes it.
* **Survivorship and venue risk:** a single venue and a single stablecoin quote. USDT
  depeg or exchange outage are tail risks to record, not model away.
* **Simulation optimism:** paper fills ignore queue position and our own market impact is
  tiny at this size, but the latency and adverse-selection assumptions still need checking
  against live order book data (Phase 7 compares predicted vs "would-have" fills).
