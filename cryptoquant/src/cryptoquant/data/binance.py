"""Public-market-data client for Binance spot, built on CCXT.

* No credentials, ever. The client refuses to start if CCXT holds an API key, and the
  private base URL is pointed at an unroutable address, so an accidental private call
  (order, account) cannot reach the exchange even through CCXT internals.
* Uses the market-data-only base ``data-api.binance.vision`` (official, documented).
* CCXT's raw ``public*`` methods are used where CCXT's unified methods drop fields we
  need (e.g. ``fetch_ohlcv`` drops taker-buy volume and trade count).
* Weight budget: Binance reports used weight in ``X-MBX-USED-WEIGHT-1M``. When our use
  passes ``max_weight_utilisation`` of the limit we pause until the next minute.
"""

from __future__ import annotations

import logging
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import ccxt

from cryptoquant.config import AppConfig
from cryptoquant.core.errors import CryptoQuantError
from cryptoquant.core.timeutils import Timeframe, utc_now_ms
from cryptoquant.core.types import Candle
from cryptoquant.data.parsing import (
    AggTrade,
    BookTicker,
    MarketMetadata,
    OrderBookSnapshot,
    parse_agg_trade,
    parse_book_ticker,
    parse_closed_klines,
    parse_depth,
    parse_symbol_info,
)
from cryptoquant.data.retry import RetryPolicy, call_with_retry

log = logging.getLogger(__name__)
T = TypeVar("T")

_UNROUTABLE_PRIVATE = "https://private-endpoints-disabled.invalid/api/v3"
KLINES_MAX_LIMIT = 1000
AGG_TRADES_MAX_LIMIT = 1000
DEFAULT_WEIGHT_LIMIT_1M = 6000  # from exchangeInfo rateLimits (REQUEST_WEIGHT / MINUTE)


@dataclass(frozen=True, slots=True)
class ClockSync:
    server_ms: int
    local_ms: int  # midpoint of the request
    offset_ms: int  # server - local
    round_trip_ms: int


class PublicMarketDataClient:
    def __init__(
        self,
        cfg: AppConfig,
        *,
        exchange: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._cfg = cfg
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._policy = RetryPolicy(
            cfg.data.rest.max_retries,
            cfg.data.rest.backoff_base_seconds,
            cfg.data.rest.backoff_max_seconds,
        )
        self._ex = exchange if exchange is not None else self._build_exchange(cfg)
        if getattr(self._ex, "apiKey", None) or getattr(self._ex, "secret", None):
            raise CryptoQuantError("market-data client must not hold exchange credentials")
        self.symbol = cfg.market.symbol
        self.symbol_id = self.symbol.replace("/", "")
        self.exchange_name = cfg.market.exchange
        self.weight_limit_1m = DEFAULT_WEIGHT_LIMIT_1M
        self.rejected_rows: list[dict[str, Any]] = []

    @staticmethod
    def _build_exchange(cfg: AppConfig) -> Any:
        ex = ccxt.binance(
            {
                "enableRateLimit": True,
                "timeout": int(cfg.data.rest.request_timeout_seconds * 1000),
                "options": {"fetchMarkets": {"types": ["spot"]}, "fetchCurrencies": False},
            }
        )
        ex.apiKey = ""
        ex.secret = ""
        ex.urls["api"]["public"] = cfg.data.rest_base_url
        ex.urls["api"]["private"] = _UNROUTABLE_PRIVATE
        # CCXT does not read the standard proxy variables by itself.
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        if proxy:
            ex.https_proxy = proxy
        return ex

    # ------------------------------------------------------------------ plumbing

    def _last_status(self) -> tuple[int | None, float | None]:
        status = getattr(self._ex, "last_http_status", None) or None
        headers = getattr(self._ex, "last_response_headers", None) or {}
        ra = {k.lower(): v for k, v in headers.items()}.get("retry-after")
        try:
            return (int(status) if status else None, float(ra) if ra is not None else None)
        except (TypeError, ValueError):
            return (None, None)

    def used_weight_1m(self) -> int | None:
        headers = getattr(self._ex, "last_response_headers", None) or {}
        v = {k.lower(): v for k, v in headers.items()}.get("x-mbx-used-weight-1m")
        return int(v) if v is not None else None

    def _throttle(self) -> None:
        used = self.used_weight_1m()
        budget = self.weight_limit_1m * self._cfg.data.max_weight_utilisation
        if used is not None and used >= budget:
            wait = 60 - (time.time() % 60) + 1
            log.warning("REST weight budget reached, pausing", extra={"used": used, "wait_s": wait})
            self._sleep(wait)

    def _call(self, what: str, fn: Callable[[], T]) -> T:
        self._throttle()
        return call_with_retry(
            fn,
            policy=self._policy,
            what=what,
            status_and_retry_after=self._last_status,
            sleep=self._sleep,
            rng=self._rng,
        )

    # ------------------------------------------------------------------ endpoints

    def clock_sync(self) -> ClockSync:
        t0 = utc_now_ms()
        resp = self._call("time", self._ex.publicGetTime)
        t1 = utc_now_ms()
        local = (t0 + t1) // 2
        server = int(resp["serverTime"])
        return ClockSync(server, local, server - local, t1 - t0)

    def fetch_market_metadata(self, symbol_id: str | None = None) -> MarketMetadata:
        sid = symbol_id or self.symbol_id
        resp = self._call("exchangeInfo", lambda: self._ex.publicGetExchangeInfo({"symbol": sid}))
        for lim in resp.get("rateLimits", []):
            if lim.get("rateLimitType") == "REQUEST_WEIGHT" and lim.get("interval") == "MINUTE":
                self.weight_limit_1m = int(lim["limit"]) // int(lim.get("intervalNum", 1))
        symbols = resp.get("symbols") or []
        if not symbols:
            raise CryptoQuantError(f"exchangeInfo returned no data for {sid}")
        return parse_symbol_info(symbols[0])

    def fetch_klines_raw(
        self,
        tf: Timeframe,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int = KLINES_MAX_LIMIT,
    ) -> list[list[Any]]:
        params: dict[str, Any] = {"symbol": self.symbol_id, "interval": tf.value, "limit": limit}
        if start_ms is not None:
            params["startTime"] = start_ms
        if end_ms is not None:
            params["endTime"] = end_ms
        return list(self._call(f"klines {tf}", lambda: self._ex.publicGetKlines(params)))

    def fetch_closed_candles(
        self, tf: Timeframe, start_ms: int, end_ms: int, *, now_ms: int | None = None
    ) -> list[Candle]:
        """All FINAL candles with open time in [start_ms, end_ms], paginated."""
        grace = int(self._cfg.data.candle_close_grace_seconds * 1000)
        out: list[Candle] = []
        rejects: list[dict[str, Any]] = []
        cursor = start_ms
        while cursor <= end_ms:
            rows = self.fetch_klines_raw(tf, cursor, end_ms)
            if not rows:
                break
            batch = parse_closed_klines(
                rows,
                exchange=self.exchange_name,
                symbol=self.symbol,
                timeframe=tf,
                now_ms=now_ms if now_ms is not None else utc_now_ms(),
                grace_ms=grace,
                rejects=rejects,
            )
            out.extend(batch)
            last_open = int(rows[-1][0])
            if len(rows) < KLINES_MAX_LIMIT:
                break
            cursor = last_open + tf.ms
        if rejects:
            log.warning("kline rows rejected", extra={"timeframe": tf.value, "count": len(rejects)})
            self.rejected_rows.extend({**r, "timeframe": tf.value} for r in rejects)
        return out

    def drain_rejected_rows(self) -> list[dict[str, Any]]:
        """Rows rejected since the last call, for the caller to record as quality events."""
        out, self.rejected_rows = self.rejected_rows, []
        return out

    def first_candle_open_ms(self, tf: Timeframe) -> int | None:
        """Open time of the very first kline the exchange has (the listing start)."""
        rows = self.fetch_klines_raw(tf, start_ms=0, limit=1)
        return int(rows[0][0]) if rows else None

    def fetch_agg_trades(
        self,
        *,
        from_id: int | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
        limit: int = AGG_TRADES_MAX_LIMIT,
    ) -> list[AggTrade]:
        params: dict[str, Any] = {"symbol": self.symbol_id, "limit": limit}
        if from_id is not None:
            params["fromId"] = from_id
        if start_ms is not None:
            params["startTime"] = start_ms
        if end_ms is not None:
            params["endTime"] = end_ms
        resp = self._call("aggTrades", lambda: self._ex.publicGetAggTrades(params))
        return [parse_agg_trade(o) for o in resp]

    def fetch_order_book(self, limit: int | None = None) -> OrderBookSnapshot:
        lim = limit or self._cfg.data.orderbook_depth_levels
        resp = self._call(
            "depth", lambda: self._ex.publicGetDepth({"symbol": self.symbol_id, "limit": lim})
        )
        return parse_depth(resp, symbol=self.symbol, local_ts_ms=utc_now_ms())

    def fetch_book_ticker(self, symbol_id: str | None = None) -> BookTicker:
        sid = symbol_id or self.symbol_id
        resp = self._call("bookTicker", lambda: self._ex.publicGetTickerBookTicker({"symbol": sid}))
        return parse_book_ticker(resp, symbol=sid, local_ts_ms=utc_now_ms())

    def fetch_fx_mid(self) -> tuple[float, BookTicker]:
        """Mid price of the configured FX pair (e.g. USDT/MXN = MXN per USDT)."""
        bt = self.fetch_book_ticker(self._cfg.account.fx_symbol.replace("/", ""))
        return bt.mid, bt
