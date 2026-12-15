"""Rolling live-book statistics: baselines for "abnormal" checks and flow metrics.

All timestamps are local receive times in ms. Nothing here is persisted history: the
monitor only knows what it observed since the process started, and says so (sample
counts) so the gate can refuse to judge "abnormal" without a baseline.

Order Flow Imbalance (OFI) follows Cont, Kukanov & Stoikov (2014): for consecutive
best-quote updates n-1 -> n,

    e_n = qB_n*1[Pb_n >= Pb_{n-1}] - qB_{n-1}*1[Pb_n <= Pb_{n-1}]
        - qA_n*1[Pa_n <= Pa_{n-1}] + qA_{n-1}*1[Pa_n >= Pa_{n-1}]

summed over a window (base units). Positive = net buying pressure at the touch.
"""

from __future__ import annotations

import statistics
import threading
from collections import deque
from dataclasses import dataclass

from cryptoquant.data.parsing import AggTrade, BookTicker
from cryptoquant.microstructure.book import BookView


@dataclass(frozen=True, slots=True)
class BookSample:
    ts_ms: int
    mid: float
    spread_bps: float
    bid_depth: float  # quote within the gate band (lower bound if not covered)
    ask_depth: float


@dataclass(frozen=True, slots=True)
class MonitorStats:
    samples: int
    median_spread_bps: float | None
    median_bid_depth: float | None
    median_ask_depth: float | None
    mid_range_bps: float | None  # (max - min) / mean mid over the volatility window
    ofi_base: float
    trades: int
    trades_per_second: float
    taker_buy_base: float
    taker_sell_base: float
    cvd_base: float  # cumulative taker buy - sell since the monitor started


class BookMonitor:
    def __init__(
        self,
        band_bps: float,
        baseline_window_s: int = 900,
        volatility_window_s: int = 60,
        flow_window_s: int = 60,
    ) -> None:
        self.band_bps = band_bps
        self.baseline_ms = baseline_window_s * 1000
        self.vol_ms = volatility_window_s * 1000
        self.flow_ms = flow_window_s * 1000
        self._samples: deque[BookSample] = deque()
        self._ofi: deque[tuple[int, float]] = deque()
        self._trades: deque[tuple[int, float, bool]] = deque()  # ts, qty, taker_sell
        self._last_ticker: BookTicker | None = None
        self.cvd_base = 0.0
        # Fed by the event loop, read from worker threads: guard the deques.
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- inputs

    def add_book(self, view: BookView) -> None:
        with self._lock:
            bid, ask = view.depth_within(self.band_bps)
            self._samples.append(BookSample(view.local_ts_ms, view.mid, view.spread_bps, bid, ask))
            self._trim(view.local_ts_ms)

    def add_ticker(self, t: BookTicker) -> None:
        with self._lock:
            prev = self._last_ticker
            self._last_ticker = t
            if prev is not None:
                e = 0.0
                if t.bid >= prev.bid:
                    e += t.bid_qty
                if t.bid <= prev.bid:
                    e -= prev.bid_qty
                if t.ask <= prev.ask:
                    e -= t.ask_qty
                if t.ask >= prev.ask:
                    e += prev.ask_qty
                self._ofi.append((t.local_ts_ms, e))
            self._trim(t.local_ts_ms)

    def add_trade(self, trade: AggTrade, local_ts_ms: int) -> None:
        with self._lock:
            sell = trade.buyer_is_maker  # buyer is maker -> the taker sold
            self._trades.append((local_ts_ms, trade.qty, sell))
            self.cvd_base += -trade.qty if sell else trade.qty
            self._trim(local_ts_ms)

    def _trim(self, now_ms: int) -> None:
        while self._samples and self._samples[0].ts_ms < now_ms - self.baseline_ms:
            self._samples.popleft()
        while self._ofi and self._ofi[0][0] < now_ms - self.flow_ms:
            self._ofi.popleft()
        while self._trades and self._trades[0][0] < now_ms - self.flow_ms:
            self._trades.popleft()

    # ---------------------------------------------------------------- outputs

    def stats(self, now_ms: int) -> MonitorStats:
        with self._lock:
            self._trim(now_ms)
            s = list(self._samples)
            recent = [x.mid for x in s if x.ts_ms >= now_ms - self.vol_ms]
            mid_range = (
                (max(recent) - min(recent)) / statistics.fmean(recent) * 1e4
                if len(recent) >= 2
                else None
            )
            buys = sum(q for _, q, sell in self._trades if not sell)
            sells = sum(q for _, q, sell in self._trades if sell)
            return MonitorStats(
                samples=len(s),
                median_spread_bps=statistics.median(x.spread_bps for x in s) if s else None,
                median_bid_depth=statistics.median(x.bid_depth for x in s) if s else None,
                median_ask_depth=statistics.median(x.ask_depth for x in s) if s else None,
                mid_range_bps=mid_range,
                ofi_base=sum(e for _, e in self._ofi),
                trades=len(self._trades),
                trades_per_second=len(self._trades) / (self.flow_ms / 1000),
                taker_buy_base=buys,
                taker_sell_base=sells,
                cvd_base=self.cvd_base,
            )
