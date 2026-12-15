# Data layer (Phase 2)

How market data gets into the database, how it is checked, and what is known about its
quality. Everything here was verified against the live Binance endpoints and the official
documentation (`github.com/binance/binance-spot-api-docs`, `github.com/binance/binance-public-data`)
on 2026-12-14.

## Sources

| Source | Endpoint | Used for |
|---|---|---|
| REST (market data only) | `https://data-api.binance.vision/api/v3` | recent candles, gap repair, depth, trades, best bid/ask, symbol filters, server time, USDT/MXN |
| WebSocket (market data only) | `wss://data-stream.binance.vision/stream?streams=...` | live closed candles (`x=true`), aggTrades, bookTicker, diff depth `@depth@100ms` (full local book, Phase 4; `data.depth_stream: partial` selects depth20) |
| Bulk archives | `https://data.binance.vision/data/spot/...` | multi-year candle history, aggTrades history (SHA-256 verified) |

`api.binance.com` returned **HTTP 451 (restricted location)** from the development
environment. The `*.binance.vision` hosts are Binance's documented market-data-only
endpoints and need no account. No credentials exist anywhere in this layer: the client
refuses to start with an API key, and CCXT's private base URL points at an unroutable
`.invalid` host.

CCXT is the exchange abstraction (rate limiting, error mapping, HTTP). Its *raw* `public*`
methods are used because `fetch_ohlcv` drops fields we need (taker-buy volume, trade count).
CCXT does not read `HTTPS_PROXY` by itself; the client passes it through.

## Formats and pitfalls found on real data

| Finding | Handling |
|---|---|
| Archive timestamps are **microseconds** from 2025-01-01, milliseconds before (verified on real 2024-12 and 2026-12 files; stated in the public-data README) | `to_ms` normalises by magnitude; seconds are rejected as ambiguous |
| Archive CSVs have no header | parser skips non-numeric first fields defensively |
| REST/WS include the in-progress candle | only candles with `now >= open + tf + grace` (REST) or `x == true` (WS) become `Candle` objects |
| 2017-09-06 12:00 UTC 4h archive row has close time = open + 4h (1 ms off the documented open + tf − 1); REST has the correct value | accepted (klines are identified by open time), logged as `kline_close_time_anomaly` |
| REST returns zero-length, zero-volume, zero-trade "candles" marking outage starts (e.g. 2017-09-06 16:00 on 4h and 1h) | rejected as `outage_placeholder`; the period remains an exchange gap. Never stored, because it would inject a flat fake price |
| `m` in aggTrades = "buyer is maker" | taker side = SELL when `m` is true |

## Verification on real data

* **Trades vs candles (2026-12-01, 1,359,856 aggTrades):** summing taker-buy quantity per
  15m window reproduces the kline taker-buy volume to 3e-14 and total volume to 2e-13
  (float rounding); summed underlying trade counts equal the kline trade counts
  (5,059,112); aggTrade ids are contiguous. This is how the taker side of `m` was confirmed.
* **Order of trust:** archive files are checked against their published SHA-256 before
  parsing; a mismatch aborts (never a warning). A re-delivered candle that differs from the
  stored one is kept as stored (it is what earlier decisions saw) and logged as
  `candle_revision`.
* `cryptoquant verify-data` re-runs the cross-checks: each timeframe rebuilt from the next
  finer one, flow bars vs kline taker-buy volume, plus descriptive statistics.

## Gaps

Binance has real gaps (maintenance and outages). After every backfill each gap is retried
once over REST. A gap the exchange cannot fill is stored as **exchange-confirmed**
(`system_state` key `confirmed_gaps:<symbol>:<tf>`) and a `exchange_gap` event is written.
Gaps are **never** filled with synthetic candles. Time before the symbol's first candle
(BTC/USDT: 2017-08-17) is not a gap.

Found in the BTC/USDT history (15m): 33 exchange gaps since listing, totalling 577 bars
(≈0.18% of bars), mostly 2017–2021. Since 2022 the only gap is 2023-03-24 12:30–13:45 UTC.
Some 4h/1h candles are missing even where finer candles exist (e.g. 4h 2018-01-04 00:00),
so higher timeframes must be read from Binance, not assumed to equal resampled lower ones.

## Freshness and reliability gate

`data.quality.assess` is required before any decision (Phase 7+). For each timeframe it
checks the newest closed candle (none missing by default), lookback coverage
(`min_history_bars`, with confirmed exchange gaps counted as covered), unexplained gaps,
and globally the exchange clock offset (only beyond the measured round-trip uncertainty) and
order-book age. Any failure returns rejection codes (`data_stale`, `data_incomplete`,
`insufficient_history`, `clock_skew`) that force NO TRADE.

## Live collector

`cryptoquant collect` runs one combined WebSocket stream:

* stores closed candles as they arrive; a skipped candle triggers REST repair
* reconnects with jittered exponential backoff; proactively before the 24 h limit; on
  `serverShutdown`; and if silent for `stream_stale_seconds`. Each reconnect repairs recent
  candle gaps over REST
* aggregates aggTrades into 1-minute taker-flow bars. A bar is `complete` only when its start
  and end are both proven and its aggTrade ids are contiguous. The first bar after
  connecting is always incomplete; incomplete bars are rebuilt from REST every 5 minutes
* keeps a full local order book in sync from the diff-depth stream and stores a snapshot
  with metrics every `orderbook_snapshot_interval_seconds` (REST fallback if the book is
  unavailable), plus liquidity-gate probes every 15 s (see docs/LIQUIDITY.md). Phase 2
  snapshots came from the 20-level stream: their 10 bps depth is a lower bound (labelled
  by the v2 migration)
* refreshes symbol filters, USDT/MXN and the clock offset periodically; writes a heartbeat
  with the current quality verdict to `system_state` every 10 s

REST weight is tracked from `X-MBX-USED-WEIGHT-1M`; above 60% of the 6000/min budget the
client pauses until the next minute. HTTP 429 waits at least `Retry-After`; HTTP 418 (IP ban)
stops the call immediately instead of retrying.

## Not available, by design

* **Historical order book:** Binance publishes none. Depth features exist only from the
  moment the collector runs.
* **Account fees:** need an authenticated call. Fees stay configured values
  (`costs.*_fee_bps`), and `market_metadata.maker/taker_fee_bps` are stored as NULL rather
  than CCXT's built-in defaults.
