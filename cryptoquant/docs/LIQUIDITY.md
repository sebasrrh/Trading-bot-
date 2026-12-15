# Order book and liquidity (Phase 4)

What the system knows about liquidity, where each number comes from, and how the
liquidity gate vetoes paper trades. Code: `src/cryptoquant/microstructure/`.

## 1. Observed vs estimated: the rule

| Kind | Meaning | Examples | Label in code / DB |
|---|---|---|---|
| **Observed** | Received from Binance at a recorded time | best bid/ask, every level of the local book, REST snapshots, trades | `basis: "observed"`, `source: local_book / rest_snapshot / partial_stream` |
| **Estimated from observed** | Arithmetic on an observed book under stated assumptions | walk-the-book impact, volume-weighted spread, exit cost priced on today's bid side | `FillEstimate`, `RoundTripCost.notes` |
| **Modelled** | Assumed where nothing was observed | half spread and impact in historical backtests | cost component `basis: "modelled"` |
| **Assumed** | Configured, never measured | taker fee (account tier needs an API key), latency slippage | cost component `basis: "assumed"` |

Hard rules:

* **No historical order books exist in this system.** Binance publishes historical
  candles and trades, not historical books. Candles are never turned into book
  snapshots, and nothing is back-filled into `orderbook_snapshots`.
* **The gate only accepts an observed `BookView`.** There is no code path that feeds it
  a modelled book, so today's liquidity can never "validate" a historical trade.
  Backtests (Phase 5) use `modelled_round_trip()` and report that basis.
* **Unknown is not empty.** A book view records how far from mid it is complete
  (`bid_floor` / `ask_ceiling`, "coverage"). Depth beyond coverage is a lower bound, and
  an order that would walk beyond it is vetoed (`insufficient_visible_depth`), never
  extrapolated.

## 2. Live order-book collection

`LocalOrderBook` keeps the **full** book from the `btcusdt@depth@100ms` diff stream,
using Binance's documented procedure (web-socket-streams.md, "How to manage a local
order book correctly"):

1. buffer diff events, 2. REST snapshot (1,000 levels, weight 50), refetch if its
`lastUpdateId` < first buffered `U`, 3. drop buffered events with `u <= lastUpdateId`,
4. apply events in order; `U > id + 1` means updates were missed.

Safety additions: the book is discarded on every (re)connect; a crossed/locked book
after an update counts as corruption and forces a resync; levels outside the snapshot's
price range are never trusted (the docs warn they are only learnt if they change); the
book is re-synced when coverage shrinks below `min_coverage_bps` (15 bps).

Why not the 20-level partial stream? On real BTC/USDT books (2026-12-15) the top 20
levels reach **0.75–0.82 bps** from mid; the 10 bps band needs about 300 levels. Depth
"within 10 bps" from that stream is therefore a severe under-estimate. Phase 2
snapshots were taken from it; migration v2 labels those rows `partial_stream` with a
note that their band depth is a lower bound. Measured reach of REST snapshots:

| Levels | Reach from mid (bid / ask) | Displayed quote depth (bid / ask) |
|---|---|---|
| 20 | 0.75 / 0.82 bps | 32k / 213k USDT |
| 100 | 3.4 / 4.5 bps | 795k / 925k USDT |
| 1,000 | 74 / 79 bps | 13.4M / 9.6M USDT |
| 5,000 | 323 / 383 bps | 33.8M / 15.3M USDT |

### Stored for later analysis

* `orderbook_snapshots` (every 60 s): top 100 levels per side, best prices, spread,
  10 bps depth, imbalance, **source, coverage, exchange event time and local receive
  time**, plus `metrics` JSON: depth and imbalance at 1/5/10/25/50 bps and 1/5/10/20
  levels (each band flagged complete or lower bound), concentration (top-level share
  and Herfindahl index within 10 bps), microprice, volume-weighted spread for the probe
  sizes, order-flow imbalance (OFI), trades per second, taker buy/sell volume and CVD.
* `liquidity_checks`: every gate verdict (probe, event, decision or manual; `event` is one check stored at every reconnect) with reasons, the
  key check values, the cost breakdown and the book's update id and age.
* `data_quality_events`: `book_synced`, `book_sync_failed` (with gap/corruption counts).

## 3. The liquidity gate

`LiquidityGate.evaluate()` returns `ok` only if **every** check passes. Any exception
returns `gate_error` (fail closed). The gate never sizes or places orders.

| Reason | Condition (defaults in `config/default.yaml`) |
|---|---|
| `stream_disconnected` / `stream_silent` | WebSocket down, or no message for 5 s |
| `book_not_synced` / `no_book` | local book syncing/desynced, or nothing to judge |
| `stale_book` | book older than 2 s (or more than 1 s in the future) |
| `incomplete_book` | fewer than 20 levels on a side |
| `insufficient_coverage` | known book does not reach the 10 bps band on both sides |
| `wide_spread` | spread > 5 bps |
| `abnormal_spread` | spread > max(1 bps, 5 x rolling 15-min median) |
| `ticker_divergence` | best quotes from bookTicker and the book differ by > 5 bps |
| `thin_book` | less than 25,000 USDT within 10 bps on either side (exit needs bids) |
| `order_too_large` | order > 1% of the thinner side's 10 bps depth |
| `depth_collapse` | 10 bps depth < 20% of its rolling median |
| `volatile_book` | mid moved > 30 bps within 60 s |
| `no_baseline` | fewer than 30 monitor samples: "abnormal" cannot be judged |
| `insufficient_visible_depth` | walking the known book cannot fill the order |
| `excessive_slippage` | entry or exit book cost (half spread + impact) > 5 bps |

Entry (buy into asks) **and** exit (sell into bids) are both checked: a long position
that cannot be exited is not acceptable.

## 4. Costs without double counting

Per fill, measured from the mid at decision time (`microstructure/costs.py`):

    total = fee + half_spread + impact + latency

* `half_spread` = touch - mid. The spread is counted once per side, never as a full
  spread on top of a book walk.
* `impact` = average fill - touch (beyond the best level only).
* `half_spread + impact` = average fill - mid: what the book walk reports as
  `book_cost_bps`. A test asserts this identity.
* `latency` = adverse move between decision and fill (assumed, 1 bp).
* `fee` = taker fee per fill (assumed 10 bps; the account tier needs an API key).

Every `SideCost` must contain each component exactly once (enforced), and the observed
and modelled paths produce the same component names, so backtests and paper trades
report comparable totals. Stress multipliers apply to fees and to the market
components separately.

## 5. Limitations and assumptions still needing live observation

* **Fee tier**: 10 bps taker is assumed, not read from the account (no credentials are
  used). Maker fills are not assumed.
* **Latency slippage** (1 bp) is a guess. Paper trading should measure mid movement
  between decision and simulated fill to replace it.
* **Displayed liquidity is not guaranteed liquidity.** Iceberg orders are invisible;
  displayed orders can be cancelled during our latency. Impact from the walk is a
  lower bound in fast markets.
* **Thresholds are not calibrated.** The 5 bps spread cap, 25k USDT minimum depth, 30 bps
  volatility trigger and 5x abnormal-spread multiple are reasonable for BTC/USDT, not
  fitted. The stored probes are there to calibrate them from real observations.
* **Baselines start empty.** After a restart the gate refuses trades until the monitor
  has 30 samples (about 15 s).
* **Our own order size (about 25 USDT) is tiny** relative to BTC/USDT depth; the gate
  will almost never bind on size. Its real job here is to catch stale data,
  disconnections, resyncs and disorderly markets.
* **Modelled backtest costs** (0.5 bps half spread + 0.5 bps impact) are deliberately far
  above the observed half spread (~0.001 bps). Whether that is conservative enough
  during historical stress periods cannot be verified: no historical books.
