# btc15m — calibrated P(S_T ≥ K | 𝓕_t) for 15-minute BTC settlements

A Python research and live (paper-only) inference system for the probability
that BTC settles at or above a strike `K` at the next `:00 / :15 / :30 / :45`
UTC boundary. It is self-contained under `quant/` and independent of the
TypeScript dashboard. In keeping with the repo's non-goals (docs/00) there is
**no order-routing layer**: the decision engine sizes *paper* positions only.

There are no retail indicators (no RSI, MACD, Bollinger, MA crosses). Every
signal estimates a quantity from microstructure, stochastic-volatility,
point-process or cross-market pricing theory.

```
quant/
  btc15m/
    core.py               event schema, settlement clock
    quant_indicators.py   incremental estimators + analytic digital fair value
    state_engine.py       bounded market state: the ONLY feature implementation
    data_pipeline.py      synthetic regime generator, replay, labelled dataset
    models_calibration.py HAR-RV-CJ, Stoikov micro-price, LightGBM residual, calibrators
    validation_ev.py      purged walk-forward CV, scoring rules, EV / Kelly backtest
    live_feed.py          Coinbase / Bitstamp / Binance WS, Robinhood REST, normalisers, simulated exchange
    recorder.py           async gzip/JSONL/Parquet capture + exact-order readers
    live_scorer.py        live engine: consumer, scheduler, scoring, safe-mode, terminal dashboard
    web_dashboard.py      local web dashboard server (SSE) + offline log viewer
    dashboard.html        the dashboard page (self-contained: no CDN, no build step)
    kalshi.py             read-only Kalshi KXBTC15M connector (paper only)
    basis.py              Coinbase vs Kalshi's index: strike-gap filter, probability correction
    composite.py          Kraken / Bitstamp / Gemini / Coinbase composite (paper correction)
    ta_strategy.py        technical-indicator classifier strategy (paper)
    lob_hawkes.py         order-book event / multivariate Hawkes analysis on recordings
    quantum/              experimental quantum vs classical research (not used by the bot)
  tests/                  66 tests incl. Kalshi paper fills and settlement, live == replay bit-exact parity (Binance and Coinbase formats)
```

## Quick start

```bash
cd quant && pip install -r requirements.txt
```

Research run: 8 synthetic days, purged walk-forward CV, scoring, backtest, and a final model. Takes about 5 minutes on 4 cores.

```bash
python -m btc15m.validation_ev --out artifacts
```

Check that the real-time feed works (connects for 5 s to Coinbase's public WebSocket and prints the live BTC-USD price, latency and source):

```bash
python -m btc15m.live_scorer --check-live
```

Run the bot on real-time BTC-USD (Coinbase, public, no API key; web dashboard on <http://127.0.0.1:8765/>):

```bash
python -m btc15m.live_scorer
```

Train a spot-only model once for Coinbase / Bitstamp. The default model also uses Binance perp inputs, which these feeds don't have, so without this the bot shows the simple formula and stays in safe mode. Takes about 5 minutes; the live engine then picks up `artifacts_spot/model.pkl` by itself.

```bash
python -m btc15m.validation_ev --preset synthetic_spot --out artifacts_spot
```

Run against the SIMULATOR instead (synthetic prices that start near 60,000; not the real BTC price):

```bash
python -m btc15m.live_scorer --sim --sim-speed 40 --duration 120
```

### Real-time feeds (`--feed`)

| `--feed` | Source | Needs | Gives |
|---|---|---|---|
| `coinbase` (default) | `wss://ws-feed.exchange.coinbase.com`: `matches` + `level2_batch` | nothing | every trade + full L2 book |
| `bitstamp` | `wss://ws.bitstamp.net`: `live_trades_btcusd` + `order_book_btcusd` | nothing | every trade + top-100 book |
| `binance` | Binance spot + USDS-M perp | a region Binance serves (HTTP 451 in the US) | spot + perp, funding, OI |
| `robinhood` | Robinhood Crypto Trading API best bid/ask, polled every 1 s | `ROBINHOOD_API_KEY`, `ROBINHOOD_PRIVATE_KEY`, `pip install cryptography` | quotes only: no trades, so no strike or settlement |

Every feed goes through the same path: raw frames are recorded as received, and one parser, `live_feed.normalize_raw`, turns them into the same `Trade` / `BookSnapshot` / `BookDelta` events, both live and in replay. For Coinbase and Bitstamp the book snapshot comes on the socket itself, so the book sync runs in `stream` mode: a disconnect or data loss invalidates the book until the exchange sends a fresh snapshot after re-subscribing. `tests/test_feeds.py` checks live == replay bit for bit with Coinbase-format messages and forced re-subscribes.

Each run writes `live_out/run_info.json` with the source and the exact engine config. Retrain from a recording with that config:

```bash
python -m btc15m.validation_ev --recorded live_out --preset live_out/run_info.json --out artifacts_live
```

The dashboard header always names the source: `LIVE: COINBASE BTC-USD`, `LIVE: BITSTAMP BTC-USD`, `SIMULATOR`, or `OFFLINE LOGS`. Until real ticks arrive it shows `WAITING FOR LIVE FEED / SAFE MODE` and no price or probability. While the engine warms up (about 15 minutes of real data) the probability reads `SAFE MODE`. The price tile updates on every tick, sent every 200 ms over the event stream.

### Paper bets vs Kalshi (`KXBTC15M`)

By default the live engine reads Kalshi's 15-minute BTC market (`KXBTC15M`) and places **paper bets with fake money** against its real quotes. It only reads public market data: no API key, no account and no orders, ever.

Check the Kalshi connection (lists the open 15-minute markets, the strike, the YES bid/ask with size, and the last official results):

```bash
python -m btc15m.live_scorer --check-kalshi
```

Train the model for Kalshi's contract once (about 5 minutes). The live engine then picks up `artifacts_kalshi/model.pkl` by itself:

```bash
python -m btc15m.validation_ev --preset kalshi_spot --out artifacts_kalshi
```

Run it, then open <http://127.0.0.1:8765/>:

```bash
python -m btc15m.live_scorer
```

How the test works:

- **Contract.** Kalshi settles on the CF Benchmarks BRTI: the strike is the 60-second average before the window opens and the result is the 60-second average before it closes. The `kalshi_spot` preset uses the same rule (`strike_rule = "avg60"`) on Coinbase prices as a proxy for the BRTI. Once Kalshi publishes a window's strike (`floor_strike`, a few seconds after it opens) the bot uses that official strike for its probability and its outcome; until then it uses its own. The strike arrives as a recorded event (`kxs`), so replay reproduces it exactly. `python -m btc15m.paper_report` prints how often our outcome matched Kalshi's, our own strike vs Kalshi's, and P&L by strategy. The dashboard shows how often our outcome matches Kalshi's official one. If a model built for another rule is loaded, the bot shows a contract-mismatch banner and stays in safe mode.
- **Fills.** Buys YES at the YES ask or NO at the NO ask (1 − YES bid), never more contracts than the visible size, in whole contracts, plus Kalshi's taker fee `ceil(0.07 · C · P · (1 − P))` rounded up to the cent per order, plus 0.5¢ slippage.
- **Settlement.** Only on Kalshi's official result (`GET /markets/{ticker}`), never on our own price.
- **Benchmark.** The same rules also bet on the simple formula (`p_base`). The model is only worth something if it beats the formula and Kalshi's own price (Brier on the same snapshots).
- **Rules, fixed for the whole test:** $1,000 start, bet only with at least 3 points of edge after fees, quarter Kelly, at most 5 % of the bankroll per window, one entry per window, entries between 30 s and 870 s before close. No daily stop: each account runs until its bankroll is too small to buy one contract. Take-profit pause: once an account is $150 above its reference (the start, then the level at its last pause), it places no new bets for 12 hours; open bets still settle. Each account (model, formula, TA) pauses on its own. Run it for 2 to 4 weeks without changing anything.

The dashboard lists every paper bet (YES or NO, contracts, price, amount staked, result and P&L), and the Decision tile shows the bet taken in the current window. The paper account is kept in `live_out/paper_state.json` and every fill in `live_out/paper_fills.jsonl`, so a restart continues the same test. If the rules or the model file change, the bot refuses to continue that account: use a new `--out` folder, or `--reset-paper` to start over. `--quotes proxy` uses our own synthetic quotes instead of Kalshi, `--quotes none` turns quotes off, and `--kalshi-base URL` points at another API host.

All Kalshi responses are recorded with the price feed, so after 1 to 2 weeks you can retrain on real data with the command above that uses `--recorded live_out`.

The `kalshi_spot` model is trained on synthetic data. On synthetic data its calibrated probability does not yet beat the simple formula for this contract, so treat early results as a test of the setup, not of the edge.

**Coinbase vs Kalshi's index (`basis.py`).** Kalshi settles on the BRTI, which averages several exchanges, and the bot reads Coinbase. Each window gives one measurement of that gap: our own strike against Kalshi's, both 60-second averages at the open. With Kalshi, all paper strategies:

- wait for Kalshi's strike before betting (`no_official_strike`);
- skip a window whose gap is over 20 bps (`strike_gap`): that much almost always means our feed was off at the open;
- bet on probabilities moved by the typical gap (median of the last windows) and widened by its spread (robust sd, 8 bps until 8 windows are measured), so a price a few bps from the strike is no longer a sure thing. Fills and scored rows keep both `p_cal` and `p_cal_adj`.

**Multi-exchange composite (`composite.py`).** From Albers, Cucuringu, Howison & Shestopaloff (2022), "Fragmentation, price formation and cross-impact in bitcoin markets" (Applied Mathematical Finance 28(5)): bitcoin prices form jointly across many venues and each venue strays from the common price. So the bot also polls the public tickers of other BRTI venues (Kraken, Bitstamp, Gemini, every second, no key) and takes the median of their fresh mids with Coinbase's. While at least one other venue is live, the correction uses today's Coinbase vs composite gap plus the composite's typical residual vs Kalshi's strike; otherwise it falls back to Coinbase's typical gap. Every reply is recorded (stream `cmp`). The BRTI itself is a volume-weighted median of order books with its own constituents, so this is an approximation. Check that the Mac reaches the venues with `python -m btc15m.composite`; `--no-composite` turns it off.

Features and models are unchanged. The dashboard shows the gap for the current window and the composite's venues. `--no-basis` turns both off. Turning it on changes the paper rules, so start a new account with `--reset-paper`.

### Third paper strategy: technical-indicator classifiers (`ta_strategy.py`)

An adaptation of Gaona, Rangel-Madariaga & Uribe (2026), "Intraday trading strategy selection under transaction costs with machine learning" (Front. Appl. Math. Stat. 12:1888767). It runs next to the model and the formula, with its own $1,000 paper account and the same betting rules, and bets at most once per window, only in its own minute before the close.

- **From the paper:** 1-minute Coinbase candles and the paper's indicators (SMA 10, EMA 10, VWAP, MACD 12/26/9, Stochastic 14/3, MOM 1, ROC 1, Bollinger 20/2, RSI 14); Decision Tree, Random Forest and XGBoost with class weights; up and down targets, several horizons and training sizes; three walk-forward stages: preliminary selection by F-beta (beta = 0.1), Bayesian hyperparameter search (Optuna TPE + Hyperband), and a final rolling out-of-sample evaluation. It bets only when the classifier says 1 for its direction.
- **Changed for a Kalshi contract:** the target is the contract outcome (YES wins = up, NO wins = down), and the horizon is the minutes left to the close (1, 3, 5, 10 or 14). The indicators are taken relative to the close, and two inputs the outcome needs are added: the distance to the strike, in bps and in units of 1-minute volatility. Stage 1 ranks configurations by F-beta minus that of a distance-only benchmark on the same rows, because near the close any model's precision rises for free. Its probability is calibrated on the out-of-sample predictions and must still clear the 3-point edge after fees against Kalshi's price.
- **Labels:** Kalshi's own strike and result for each settled window, where the API serves them; otherwise the 1-minute proxy (the 60-second averages from candles).

Train it on the Mac (fetches the history; about 10-20 minutes for 60 days), then restart the bot. It picks up `artifacts_ta/ta_model.pkl` by itself:

```bash
python -m btc15m.ta_strategy train --days 60 --out artifacts_ta
```

The training prints each stage, and `artifacts_ta/ta_report.json` keeps the full report. A retrained TA model starts a new TA paper account without touching the model and formula test. `--no-ta` turns it off.

### Order-book events and Hawkes intensities (`lob_hawkes.py`)

Ideas taken from Raffaelli, Fiori & Lillo (2026), "Forecasting Bitcoin price movements using multivariate Hawkes processes and limit order book data". The paper predicts the sign of the next mid-price change, seconds ahead, with no costs. That is not a 15-minute bet, so the useful parts are added as **inputs and diagnostics**, not as a fourth strategy.

- **New features in every snapshot (per venue, incremental, zero-lookahead):**
  - `bi_l5`: the paper's Base Imbalance at depth 5, ((P1bid − P5bid) − (P5ask − P1ask)) / sum.
  - The top of book is classified into the paper's six event types: mid up (c+), mid down (c−), bid size up (l+), ask size up (l−), ask size down (s), bid size down (b). Each type feeds exponential-kernel intensities (10 s and 60 s), giving `hk_mid_imb_10/60` (c+ vs c−), `hk_press_imb_10/60` (buy pressure l+, s vs sell pressure l−, b), `hk_liq_imb_60` and `hk_mid_rate_60`.
  - Existing models do not change: they keep the feature list they were fit with. The new columns only count after a retrain.
- **Research script on your own recording:**
  - event counts and the transition matrix;
  - BI vs the next return, raw and decile-sorted Pearson;
  - a multivariate Hawkes fit with exponential kernels (least squares + l1, FISTA) on random 2-minute scenarios, comparing HawkesSign with an MA5 benchmark, with no cost and paying half the spread;
  - the fitted branching ratios;
  - the decile correlation of each new feature with the BTC return to the 15-minute close.

```bash
python -m btc15m.lob_hawkes --live-dir live_v2
```

Simplifications: COE (the paper's best model) is replaced by a BI-linear fit; the Hawkes fit is on a time grid (dt 20 ms) with one shared decay chosen by loss. Coinbase sends level-2 changes but the bot keeps only the top-of-book transitions, so the event counts differ from the paper's LOBSTER-style data.

### Quantum research engine (experimental, `btc15m/quantum/`, branch `research/quantum-crypto-engine`)

Research only: it does not trade, place orders, or touch the live bot, its paper accounts or its dashboard. It asks whether quantum machine-learning models predict 15-minute BTC direction better, net of costs, than equally tuned classical ones.

- Models: a variational quantum classifier (VQC), a three-class quantum neural network (QNN, Born-rule readout, parameter-shift gradients) and quantum-kernel SVMs (ZZ and ring feature maps). They run on an exact numpy statevector simulator, so no new dependency is needed.
- Benchmarks: logistic regression, MLP, RBF and polynomial SVMs, XGBoost and LightGBM, on the same inputs and also on all features.
- Validation: chronological walk-forward with embargo and a final untouched holdout. Every model gets the same tuning budget. Costs, Sharpe, drawdown and block-bootstrap CIs are reported. Each quantum vs classical comparison is classed A-D with Bonferroni-adjusted CIs.
- Diagnostics: barren-plateau and kernel-concentration checks, plus positive and negative synthetic controls.
- Also: QAOA strategy selection (vs exhaustive search, simulated annealing, greedy), a Hawkes order-flow model fitted by maximum likelihood, a calibrated stacked ensemble (all models vs classical only), sensitivity sweeps, frozen models with a forward paper ledger, a separate experimental dashboard and a final report.
- Docs: `docs/quantum/00_existing_system.md`, `01_literature_review.md` (verified sources), `02_methods_and_protocol.md`.

Run, in order (all write to `artifacts_quantum/`):

```bash
python -m btc15m.quantum.experiment --days 120 --out artifacts_quantum
```

```bash
python -m btc15m.quantum.sensitivity --days 120 --out artifacts_quantum
```

```bash
python -m btc15m.quantum.qaoa --out artifacts_quantum
```

```bash
python -m btc15m.quantum.hawkes --live-dir live_v2 --out artifacts_quantum
```

```bash
python -m btc15m.quantum.paper freeze --days 60 --out artifacts_quantum
```

```bash
caffeinate -i python -m btc15m.quantum.paper forward --out artifacts_quantum
```

```bash
python -m btc15m.quantum.dashboard --out artifacts_quantum
```

```bash
python -m btc15m.quantum.final_report --out artifacts_quantum
```

The experiment downloads 120 days of Coinbase 1-minute candles (cached for reruns) and writes `quantum_report.md` and `.json`. The forward ledger runs until stopped (one cycle every 15 minutes, paper only); `python -m btc15m.quantum.paper verify` checks its hash chain and `summary` prints results. The dashboard is at <http://127.0.0.1:8766/>, separate from the bot's.

### Web dashboard

The live engine serves a web dashboard while it runs. Open <http://127.0.0.1:8765/> in a browser.

- **Live tab:** the calibrated probability, the time left to settlement, price vs strike, the paper decision and why, and safe-mode status. It also shows the paper test vs Kalshi (model and formula P&L, agreement with Kalshi's official results, Brier vs Kalshi's price), probability, price and bankroll charts, feed health, and settled windows with running Brier scores.
- **Research tab:** reads `artifacts/report.json` and shows out-of-sample accuracy, bootstrap confidence intervals, the calibration curve, results by market regime, the backtest and feature importance.

Use `--web-port 0` to turn it off, `--web-port N` for another port, and `--report PATH` to point at a different research report. It binds to 127.0.0.1 only.

To look at saved logs when the bot is not running:

```bash
python -m btc15m.web_dashboard --live-dir live_out --report artifacts/report.json
```

Retrain from what the live engine recorded (the run's own engine config):

```bash
python -m btc15m.validation_ev --recorded live_out --preset live_out/run_info.json --out artifacts_live
```

Tests:

```bash
python -m pytest -q tests
```

---

## 1. Analytic fair value and the volatility anchor

**Payoff.** The contract pays 1 if `S_T ≥ K`. `T` is the next 15-minute
boundary and `τ = T − t` is in seconds. `S_T` is the settlement-venue
15-minute candle close: the last trade with exchange time `< T`.
`K` follows `strike_rule`: `open` (the candle open, which is the default),
`prev_close`, or `round:<step>`.

**Variance forecast: HAR-RV-CJ on a 5-second previous-tick grid.** Returns
`r_i` are sampled from the settlement-venue mid. Over windows of 5 min, 15 min
and 1 h the state engine keeps:

| estimator | definition | robust to jumps |
|---|---|---|
| RV | Σ r_i² | no (estimates QV = IV + Σ J²) |
| Bipower Variation | (π/2) Σ \|r_i\|\|r_{i−1}\| | yes |
| MedRV | π/(6−4√3+π) Σ med(\|r_{i−1}\|,\|r_i\|,\|r_{i+1}\|)² | yes |
| Jump | max(RV − BPV, 0) | — |

Everything is kept as a variance rate per second. The forecast is a log-HAR
with continuous (C = BPV) and jump components:

```
ln RV_{t,t+15m} = b0 + b1 ln C_5m + b2 ln C_15m + b3 ln C_1h + b4 ln(1 + J_15m/C_15m) + ε
σ̂²_rate         = exp(x'b + s²_ε/2)                (log-normal bias correction)
```

It is fitted by ridge OLS on each training fold only. The target is forward
15-minute realised variance, a label-side column that is never a feature. If a
fresh short-dated ATM IV is available (`ImpliedVol` events), the forecast is
blended: `σ² = w·IV² + (1−w)·σ̂²_HAR`.

**Digital with drift, skew, smile and settlement noise.** With
`V = σ̂² τ`, `η² = (half-spread)²` (the settlement print lands on the bid or
the ask), `μτ = funding/8h · τ` (carry), and Gram–Charlier horizon skew
`γ_τ = ½ γ̂_5s / √(τ/5s)` taken from realised skewness:

```
d2 = (ln(S/K) + μτ − V/2) / √(V + η²)
p0 = Φ(d2) + φ(d2)·(γ_τ/6)·(d2² − 1) − φ(d1)·(∂σ/∂z)/σ
```

The last term is the smile correction. A digital is the negative strike
derivative of a call, so `−vega·∂σ/∂K`. The slope comes from a 25-delta risk
reversal under a sticky-z smile: `∂σ/∂z ≈ RR25/1.349`. The standardised
moneyness is `z_t = ln(S_t/K)/(σ̂√τ)`. The reflection-principle (Brownian
bridge) touch probability `2Φ(−|ln S/K|/σ̂√τ)` is used as a feature.
`logit(p0)` is the LightGBM `init_score`, so the trees model the residual
only.

On synthetic data the prior alone is already well calibrated (ECE ≈ 0.015).

## 2. Microstructure and flow state (incremental, zero-lookahead)

All estimators live in `quant_indicators.py` and are composed per venue in
`state_engine.VenueState`:

| block | estimator |
|---|---|
| Kyle's λ | EW regression of bar mid-return (bps) on bar signed notional ($M) at 2 s and 30 s bars. λ, R², t-stat; `λ_30s/λ_2s` is the permanent share of impact |
| VPIN | equal-volume buckets with exact aggressor side (Binance `m` flag, Lee–Ready fallback), mean \|V_B−V_S\|/V over 50 buckets, empirical-CDF rank, volume-clock speed |
| Intensity / Hawkes | exponential-kernel intensities at τ = 2 s, 30 s, 300 s (the Hawkes sum statistic), burst ratio λ_2s/λ_300s, buy/sell intensity imbalance, Fano-factor branching ratio `n̂ = 1 − 1/√F`, offline exp-kernel Hawkes MLE as a research diagnostic |
| Book | L1 imbalance, 5-level and decay-weighted 10-level depth imbalance, weighted micro-price `I·a + (1−I)·b` with its dislocation from mid, Stoikov G¹(I,S) micro-price adjustment fitted per fold |
| OFI | Cont–Kukanov–Stoikov e_n on every top-of-book change, summed over 5/30/120 s and normalised by EW top depth |
| Trade sign | signed-notional imbalance over 10/60/300 s, Lee–Ready agreement, Amihud illiquidity (60 s bars), volume-weighted effective spread |
| Cross-venue | perp−spot basis and its EW z-score, lead−lag return spreads `r_perp − r_spot` at 1/5/30 s, funding, mark premium, ΔOI over 5 minutes |
| Regime | vol percentile (24 h minute history), vol decile, spread regime (per-fold quantiles), τ bucket |

Composite, scale-free features carry the theory directly into probability
space. For example, `z_flow = λ̂ · Q_60s / (σ̂√τ)` is the expected Kyle impact
of recent flow in units of the remaining standard deviation.

**Parity rules.** These are what make live features equal backtest features:

1. **Only events mutate state.** Queries are pure. A snapshot at `t` depends
   only on events with arrival time `< t`, and never on how often or when the
   state was queried. A test asserts identical features at 1 s and 5 s cadence.
2. **No running sums that expire by subtraction.** Rolling windows are
   fixed-size rings or time buckets summed at query time, and EW estimators
   decay multiplicatively. Memory is O(1) in uptime and there is no float
   drift.
3. **One snapshot definition.** `SnapshotScheduler` takes snapshots on an
   epoch-aligned grid before applying the first message past each grid point.
   That is a strict backward as-of join, shared by replay and live.
   `data_pipeline.asof_join` (`merge_asof`, `allow_exact_matches=False`)
   applies the same rule to external series.

## 3. Residual model, regimes, calibration

* **LightGBM** uses binary log-loss with `init_score = logit(p0)`. It is
  monotone non-decreasing in `z`, `ln S/K` and the prior logit, and uses small
  trees (7 leaves, large `min_data_in_leaf`).
* **L2 logistic baseline** uses the prior logit as a fixed offset (`LinearOffsetLogit`).
* **The effective sample is the number of windows, not snapshots.** Three
  choices in `ProbabilityModel` follow from that. Each one was needed on this
  data:
  1. **Strike augmentation.** `S_T` is observed, so every strike's outcome is
     known. Each training snapshot is replicated at strikes `z' ~ U(−2.5, 2.5)`.
     This turns one bit per window into a sample of the terminal distribution,
     and the trees can no longer memorise window identity.
  2. **Reflection-symmetry augmentation.** Under `ln S → −ln S` every
     direction-carrying feature flips sign and the outcome flips. Without
     this, the trees learned the training period's *realised drift*
     (calm-regime bias of +0.05 to +0.12), which is pure finite-sample noise.
  3. **`feature_set='fast'`.** Slowly varying *levels* (Amihud, funding, OI,
     λ levels, vol levels) act as window identifiers when there are a few
     hundred labels. Their information enters through the prior (σ̂, carry,
     skew) and through scale-free composites instead. Use `'all'` with months
     of history.
* **Out-of-fold calibration.** Inside each training fold the windows are
  split in time into fit, early-stopping and calibration slices, with one
  purged window between each. Isotonic, Platt, temperature and beta
  (Kull et al. 2017) calibrators are fitted on the calibration slice using real
  strikes plus their mirror images. All are reported, and drift is checked by
  volatility regime, τ bucket and (on synthetic data) the true regime.

## 4. Validation, scoring, execution

* **`PurgedWalkForwardCV`.** Folds are blocks of whole windows, so one label
  is never split. The window before each test block is purged, because the
  HAR target looks 900 s ahead. Training is expanding, and there is an
  optional embargoed post-test mode.
* **Scores.** Brier with the Murphy decomposition `REL − RES + UNC`,
  log-loss, ECE, AUC and sharpness. Improvement over the prior has a 95% CI
  from a window-block bootstrap.
* **`DecisionEngine`.** It is shared by the backtest and the live engine. YES
  cost is `ask + slip + fee(ask)` and NO cost is `(1−bid) + slip + fee(1−bid)`.
  The fee is `0.07·c(1−c)` per contract (taker-style), or flat. It abstains
  when net edge is below the threshold, outside the τ gate, at the per-window
  cap, or after a daily drawdown halt. It sizes with `α · f*`, where
  `f* = (q − c)/(1 − c)`, capped per window.

### Results on the synthetic market

These come from the default run (`python -m btc15m.validation_ev`): 8 days,
5 purged folds, 461 out-of-sample windows.

| | log-loss | Brier | reliability | resolution | ECE | AUC |
|---|---|---|---|---|---|---|
| analytic prior `p0` | 0.4428 | 0.1500 | 0.0003 | 0.0993 | 0.015 | 0.864 |
| naive market quote | 0.4540 | 0.1527 | 0.0003 | 0.0966 | 0.016 | 0.860 |
| linear + offset | 0.4306 | 0.1454 | 0.0003 | 0.1040 | 0.014 | 0.872 |
| LightGBM + temperature | 0.4356 | 0.1462 | 0.0005 | 0.1034 | 0.018 | 0.871 |

Change in log-loss against the prior, with a window-bootstrap 95% CI:

* linear: −0.0122 (−0.018, −0.007)
* LightGBM: −0.0073 (−0.017, +0.002). Its CI includes 0 in this run; with 4 folds it was −0.0091 (−0.017, −0.002).

By true regime, LightGBM log-loss moves from the prior's value to the
model's:

* informed flow: 0.307 → 0.257
* liquidation/jump: 0.278 → 0.231
* calm: 0.486 → 0.492, slightly worse

With only about 460 training windows, the offset-logistic baseline is as good
as or better than the trees. Expect that ranking to flip only with much
longer histories.

Hawkes MLE on the perp arrivals gives branching ratios of 0.25 (calm),
0.22 (informed) and 0.53 (jump), against the generator's true values of 0.3,
0.4 and 0.7. The fit runs on unpacked 1-second aggregates, so it is biased low.

`report.json` holds the full tables. The synthetic market is a
plumbing and identification test bed with known structure. The backtest
quotes come from a deliberately naive market maker, so **the PnL numbers
are not evidence of edge on a real venue**.

## 5. Live engine

```
WS spot (aggTrade, depth@100ms) ─┐                      ┌─> Recorder: raw/…/venue.jsonl.gz,
WS perp (aggTrade, bookTicker,   ├─> asyncio.Queue ──>  │   scored/*.jsonl + parquet, settlements.jsonl
         markPrice@1s)           │   (RawMsg text +     Consumer ──> MarketState.on_event  (O(1), bounded)
REST depth resync / OI poll ─────┘    arrival ns + seq)    └─> SnapshotScheduler.due(recv) → snapshot
                                                                → model → EV/Kelly → safe-mode → log
```

* **Ingestion.** Producers read a frame, stamp arrival ns and a global
  sequence number, and `put_nowait`. There is no JSON parsing on the socket
  path. Reconnects use exponential backoff with full jitter, protocol pings,
  and a no-data watchdog. Binance's 24-hour disconnect is handled as just
  another reconnect. On queue overflow the message is dropped and counted, and
  an in-band `Control('data_loss')` invalidates that venue's book. It is
  recorded, so replay reproduces it.
* **Book sync.** `DepthSynchronizer` implements the Binance rules: spot
  `U ≤ L+1 ≤ u` then `U = u_prev+1`; futures `U ≤ L ≤ u` then `pu = u_prev`.
  Any gap invalidates the book, buffers diffs and triggers a REST snapshot.
* **Parity.** The live state is the same `MarketState` built from the
  model artifact's own `EngineConfig`. `tests/test_parity.py` runs the live
  engine against the simulated exchange with injected depth gaps and REST
  resyncs, replays its recording, and asserts that every feature of every
  snapshot is **bit-identical**.
* **Warm-up.** The engine abstains until there are 15 minutes of 5 s
  returns, valid books on both venues, fresh top-of-book and a known `K`.
* **Safe mode.** It abstains (and still logs) on any of: warming up, stale
  feed, clock skew, book resync, data loss in the last 30 s, a disconnected
  producer, more than 35% NaN features, inference over budget (50 ms), or
  scoring lag. The dashboard shows feed age, skew, gaps/resyncs, reconnects,
  queue depth, p50/p99 inference latency, live Brier and log-loss on
  settled windows, and paper PnL.
* **p_mkt.** Live mode has no market quote by default (`NoQuotes`, which
  abstains with `no_quote`). Plug a real binary or options venue into the
  `quote(snap, pred)` interface. `--proxy-quotes` uses the naive diffusion
  quote, for demos only.

Caveats: the Binance code paths (URLs, message formats, sync rules) follow
Binance's public docs, but they could not be exercised from this sandbox,
which has no network route to Binance. Everything else was run end to end
offline against the simulated exchange. A model trained on synthetic data uses
synthetic scale constants (such as the VPIN bucket size), so record real data
and retrain before reading anything into live probabilities.
