"""Historical data manager: backfill, gap detection/repair and consistency checks.

Backfill plan for [start, end]:
  * whole calendar months strictly before the current month  -> monthly archive
  * days of the current month before today                     -> daily archive
  * anything still missing (today, unpublished files, 404s)    -> REST
Every archive file is checksum-verified; every candle is validated on parse.

Gaps. Binance has real gaps (exchange maintenance and outages). After an attempted
REST repair, a gap the exchange itself does not fill is recorded as an
**exchange-confirmed gap** in ``system_state``. It is never filled with synthetic
candles. Quality checks distinguish confirmed gaps from unexplained ones.
"""

from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from sqlalchemy.orm import Session, sessionmaker

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import (
    Timeframe,
    floor_to_timeframe,
    last_closed_open_time,
    ms_to_dt,
    utc_now_ms,
)
from cryptoquant.core.types import Candle
from cryptoquant.data.archive import (
    ArchiveCandles,
    BinanceArchive,
    daily_agg_trades,
    daily_klines,
    monthly_klines,
)
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.flow import FlowAggregator
from cryptoquant.db.repository import (
    candle_open_times,
    get_state,
    load_candles,
    record_data_quality_event,
    set_state,
    write_candles,
    write_flow_bars,
)
from cryptoquant.db.session import session_scope

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Gap:
    """Missing candles with open times in [start_ms, end_ms] (inclusive)."""

    start_ms: int
    end_ms: int
    timeframe: Timeframe

    @property
    def missing_bars(self) -> int:
        return (self.end_ms - self.start_ms) // self.timeframe.ms + 1

    def as_dict(self) -> dict[str, object]:
        return {
            "start": ms_to_dt(self.start_ms).isoformat(),
            "end": ms_to_dt(self.end_ms).isoformat(),
            "missing_bars": self.missing_bars,
        }


@dataclass(slots=True)
class BackfillReport:
    timeframe: Timeframe
    start_ms: int
    end_ms: int
    archive_files: int = 0
    archive_missing: int = 0
    candles_received: int = 0
    candles_inserted: int = 0
    duplicates: int = 0
    revisions: int = 0
    rest_ranges: int = 0
    rejected_rows: int = 0
    anomalies: int = 0
    gaps_after: list[Gap] = field(default_factory=list)


def find_gaps(open_times: list[int], start_ms: int, end_ms: int, tf: Timeframe) -> list[Gap]:
    """Missing aligned open times in [start_ms, end_ms] given sorted stored open times."""
    first = floor_to_timeframe(start_ms, tf)
    if first < start_ms:
        first += tf.ms
    last = floor_to_timeframe(end_ms, tf)
    gaps: list[Gap] = []
    expected = first
    for t in open_times:
        if t < first or t > last:
            continue
        if t > expected:
            gaps.append(Gap(expected, t - tf.ms, tf))
        expected = max(expected, t + tf.ms)
    if expected <= last:
        gaps.append(Gap(expected, last, tf))
    return gaps


def _confirmed_key(symbol: str, tf: Timeframe) -> str:
    return f"confirmed_gaps:{symbol}:{tf.value}"


def _month_starts(start: date, end: date) -> list[date]:
    out, d = [], date(start.year, start.month, 1)
    while d <= end:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


class HistoryManager:
    def __init__(
        self,
        cfg: AppConfig,
        factory: sessionmaker[Session],
        client: PublicMarketDataClient,
        archive: BinanceArchive | None,
        *,
        clock: Callable[[], int] = utc_now_ms,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._factory = factory
        self._client = client
        self._archive = archive
        self.exchange = cfg.market.exchange
        self.symbol = cfg.market.symbol
        self._grace_ms = int(cfg.data.candle_close_grace_seconds * 1000)

    # ------------------------------------------------------------ writing

    def _store(self, candles: list[Candle], source: str, rep: BackfillReport) -> None:
        rejected = self._client.drain_rejected_rows()
        if not candles and not rejected:
            return
        with session_scope(self._factory) as s:
            for r in rejected:
                rep.rejected_rows += 1
                record_data_quality_event(
                    s,
                    str(r.get("issue", "invalid_kline")),
                    source=source,
                    symbol=self.symbol,
                    timeframe=str(r.get("timeframe")),
                    details=r,
                )
            res = write_candles(s, candles, source)
        rep.candles_received += res.received
        rep.candles_inserted += res.inserted
        rep.duplicates += res.duplicates_in_batch
        rep.revisions += res.revisions

    def _store_archive(
        self,
        parsed: ArchiveCandles,
        tf: Timeframe,
        start_ms: int,
        end_ms: int,
        rep: BackfillReport,
    ) -> None:
        self._store(
            [c for c in parsed.candles if start_ms <= c.open_time_ms <= end_ms], "archive", rep
        )
        if parsed.rejected or parsed.anomalies:
            rep.rejected_rows += len(parsed.rejected)
            rep.anomalies += len(parsed.anomalies)
            with session_scope(self._factory) as s:
                for item in parsed.rejected:
                    record_data_quality_event(
                        s,
                        "archive_row_rejected",
                        source="archive",
                        symbol=self.symbol,
                        timeframe=tf.value,
                        details={"file": parsed.filename, **item},
                    )
                for item in parsed.anomalies:
                    record_data_quality_event(
                        s,
                        "kline_close_time_anomaly",
                        source="archive",
                        symbol=self.symbol,
                        timeframe=tf.value,
                        details={"file": parsed.filename, **item},
                    )

    def listing_start_ms(self, tf: Timeframe) -> int:
        """First candle the exchange has; time before it is not a gap. Cached in state."""
        key = f"listing_start:{self.symbol}:{tf.value}"
        with session_scope(self._factory) as s:
            st = get_state(s, key)
        if st is not None:
            return int(st["open_time_ms"])
        first = self._client.first_candle_open_ms(tf)
        if first is None:
            return 0
        with session_scope(self._factory) as s:
            set_state(s, key, {"open_time_ms": first, "iso": ms_to_dt(first).isoformat()})
            # Older runs may have recorded pre-listing time as an exchange gap: prune it.
            gkey = _confirmed_key(self.symbol, tf)
            gst = get_state(s, gkey)
            if gst and gst.get("gaps"):
                kept = [[a, b] for a, b in gst["gaps"] if int(b) >= first]
                if len(kept) != len(gst["gaps"]):
                    set_state(s, gkey, {**gst, "gaps": kept})
        return first

    # ------------------------------------------------------------ backfill

    def backfill(
        self, tf: Timeframe, start_ms: int, end_ms: int | None = None, *, use_archive: bool = True
    ) -> BackfillReport:
        now = self._clock()
        last_closed = last_closed_open_time(now, tf, self._grace_ms)
        end_ms = last_closed if end_ms is None else min(end_ms, last_closed)
        start_ms = max(floor_to_timeframe(start_ms, tf), self.listing_start_ms(tf))
        rep = BackfillReport(tf, start_ms, end_ms)
        if end_ms < start_ms:
            return rep

        if use_archive and self._archive is not None:
            self._backfill_archives(tf, start_ms, end_ms, rep, now)

        # REST for whatever is still missing (recent bars, unpublished files).
        with session_scope(self._factory) as s:
            have = candle_open_times(s, self.symbol, tf, start_ms, end_ms)
        confirmed = {(g.start_ms, g.end_ms) for g in self.confirmed_gaps(tf)}
        for gap in find_gaps(have, start_ms, end_ms, tf):
            if (gap.start_ms, gap.end_ms) in confirmed:
                continue
            rep.rest_ranges += 1
            candles = self._client.fetch_closed_candles(tf, gap.start_ms, gap.end_ms, now_ms=now)
            self._store([c for c in candles if start_ms <= c.open_time_ms <= end_ms], "rest", rep)

        rep.gaps_after = self.reconcile_gaps(tf, start_ms, end_ms)
        log.info(
            "backfill done",
            extra={
                "timeframe": tf.value,
                "start": ms_to_dt(start_ms).isoformat(),
                "end": ms_to_dt(end_ms).isoformat(),
                "inserted": rep.candles_inserted,
                "archive_files": rep.archive_files,
                "rest_ranges": rep.rest_ranges,
                "revisions": rep.revisions,
                "gaps": len(rep.gaps_after),
            },
        )
        return rep

    def _backfill_archives(
        self, tf: Timeframe, start_ms: int, end_ms: int, rep: BackfillReport, now_ms: int
    ) -> None:
        assert self._archive is not None
        today = ms_to_dt(now_ms).date()
        this_month = date(today.year, today.month, 1)
        start_d = ms_to_dt(start_ms).date()
        end_d = ms_to_dt(end_ms).date()
        with session_scope(self._factory) as s:
            have = candle_open_times(s, self.symbol, tf, start_ms, end_ms)  # sorted
        # Bars inside exchange-confirmed gaps never existed: count them as covered so
        # months containing an outage are not re-read on every run.
        confirmed = self.confirmed_gaps(tf)
        if confirmed:
            extra = [t for g in confirmed for t in range(g.start_ms, g.end_ms + 1, tf.ms)]
            have = sorted(set(have).union(extra))
        per_day = 86_400_000 // tf.ms

        def complete(lo: int, hi: int) -> bool:
            lo, hi = max(lo, start_ms), min(hi, end_ms)
            if hi < lo:
                return True
            expected = (hi - lo) // tf.ms + 1
            return bisect_right(have, hi) - bisect_left(have, lo) >= expected

        for m in _month_starts(start_d, end_d):
            m_lo = int(datetime(m.year, m.month, 1, tzinfo=UTC).timestamp() * 1000)
            nxt = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
            m_hi = int(datetime(nxt.year, nxt.month, 1, tzinfo=UTC).timestamp() * 1000) - tf.ms
            if complete(m_lo, m_hi):
                continue
            candles = None
            if m < this_month:
                candles = self._archive.candles(
                    monthly_klines(self._client.symbol_id, tf, m.year, m.month),
                    exchange=self.exchange,
                    symbol=self.symbol,
                )
            if candles is not None:
                rep.archive_files += 1
                self._store_archive(candles, tf, start_ms, end_ms, rep)
                continue
            if m < this_month:
                rep.archive_missing += 1
            # Monthly file not available (current month, or not yet published): dailies.
            d = max(m, start_d)
            while d < nxt and d <= end_d and d < today:
                d_lo = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
                if not complete(d_lo, d_lo + (per_day - 1) * tf.ms):
                    daily = self._archive.candles(
                        daily_klines(self._client.symbol_id, tf, d),
                        exchange=self.exchange,
                        symbol=self.symbol,
                    )
                    if daily is None:
                        rep.archive_missing += 1
                    else:
                        rep.archive_files += 1
                        self._store_archive(daily, tf, start_ms, end_ms, rep)
                d += timedelta(days=1)

    # ------------------------------------------------------------ gaps

    def confirmed_gaps(self, tf: Timeframe) -> list[Gap]:
        with session_scope(self._factory) as s:
            st = get_state(s, _confirmed_key(self.symbol, tf)) or {}
        return [Gap(int(a), int(b), tf) for a, b in st.get("gaps", [])]

    def reconcile_gaps(self, tf: Timeframe, start_ms: int, end_ms: int) -> list[Gap]:
        """Try REST once for each unexplained gap; record those the exchange can't fill."""
        with session_scope(self._factory) as s:
            have = candle_open_times(s, self.symbol, tf, start_ms, end_ms)
        gaps = find_gaps(have, start_ms, end_ms, tf)
        confirmed = {(g.start_ms, g.end_ms) for g in self.confirmed_gaps(tf)}
        remaining: list[Gap] = []
        newly_confirmed: list[Gap] = []
        for g in gaps:
            if (g.start_ms, g.end_ms) in confirmed:
                remaining.append(g)
                continue
            candles = self._client.fetch_closed_candles(
                tf, g.start_ms, g.end_ms, now_ms=self._clock()
            )
            dummy = BackfillReport(tf, g.start_ms, g.end_ms)
            self._store(
                [c for c in candles if g.start_ms <= c.open_time_ms <= g.end_ms],
                "rest_repair",
                dummy,
            )
            with session_scope(self._factory) as s:
                still = find_gaps(
                    candle_open_times(s, self.symbol, tf, g.start_ms, g.end_ms),
                    g.start_ms,
                    g.end_ms,
                    tf,
                )
            newly_confirmed.extend(still)
            remaining.extend(still)
        if newly_confirmed:
            with session_scope(self._factory) as s:
                key = _confirmed_key(self.symbol, tf)
                st = get_state(s, key) or {"gaps": []}
                st["gaps"] = sorted(
                    {(int(a), int(b)) for a, b in st["gaps"]}
                    | {(g.start_ms, g.end_ms) for g in newly_confirmed}
                )
                set_state(s, key, st)
                for g in newly_confirmed:
                    record_data_quality_event(
                        s,
                        "exchange_gap",
                        source="rest",
                        symbol=self.symbol,
                        timeframe=tf.value,
                        details=g.as_dict(),
                    )
        return remaining

    # ------------------------------------------------------------ consistency

    def check_resample_consistency(
        self,
        fine: Timeframe,
        coarse: Timeframe,
        start_ms: int,
        end_ms: int,
        rel_tol: float = 1e-9,
    ) -> dict[str, object]:
        """Rebuild ``coarse`` candles from ``fine`` ones and compare with stored ``coarse``.

        Only coarse bars whose fine bars are all present are compared. Volume uses a
        relative tolerance (float summation); prices must match exactly.
        """
        if coarse.ms % fine.ms:
            raise ValueError("coarse timeframe must be a multiple of the fine one")
        n = coarse.ms // fine.ms
        with session_scope(self._factory) as s:
            fines = load_candles(s, self.symbol, fine, start_ms, end_ms + coarse.ms)
            coarses = load_candles(s, self.symbol, coarse, start_ms, end_ms)
        by_bucket: dict[int, list[object]] = {}
        for r in fines:
            by_bucket.setdefault(floor_to_timeframe(r.open_time_ms, coarse), []).append(r)
        compared = mismatched = skipped = 0
        examples: list[dict[str, object]] = []
        mismatch_times: list[int] = []
        for c in coarses:
            parts = by_bucket.get(c.open_time_ms, [])
            if len(parts) != n:
                skipped += 1
                continue
            compared += 1
            o = parts[0].open  # type: ignore[attr-defined]
            h = max(p.high for p in parts)  # type: ignore[attr-defined]
            lo = min(p.low for p in parts)  # type: ignore[attr-defined]
            cl = parts[-1].close  # type: ignore[attr-defined]
            v = sum(p.volume for p in parts)  # type: ignore[attr-defined]
            ok = (o, h, lo, cl) == (c.open, c.high, c.low, c.close) and abs(
                v - c.volume
            ) <= rel_tol * max(1.0, c.volume) + 1e-8
            if not ok:
                mismatched += 1
                mismatch_times.append(c.open_time_ms)
                if len(examples) < 5:
                    examples.append(
                        {
                            "open_time": ms_to_dt(c.open_time_ms).isoformat(),
                            "stored": [c.open, c.high, c.low, c.close, c.volume],
                            "rebuilt": [o, h, lo, cl, v],
                        }
                    )
        # Persist (idempotently) so later phases can see which coarse bars disagree with
        # their finer-grained components. Exchange data is never overwritten.
        with session_scope(self._factory) as s:
            set_state(
                s,
                f"resample_mismatches:{self.symbol}:{fine.value}:{coarse.value}",
                {
                    "open_times_ms": mismatch_times,
                    "compared": compared,
                    "checked_range": [start_ms, end_ms],
                },
            )
        return {
            "fine": fine.value,
            "coarse": coarse.value,
            "compared": compared,
            "mismatched": mismatched,
            "skipped_incomplete": skipped,
            "examples": examples,
        }

    # ------------------------------------------------------------ trade flow

    def backfill_flow_archive(
        self, day: date, interval: Timeframe = Timeframe.M1
    ) -> dict[str, int]:
        """Rebuild one UTC day of flow bars from the verified aggTrades archive."""
        assert self._archive is not None
        trades = self._archive.agg_trades(daily_agg_trades(self._client.symbol_id, day))
        if trades is None:
            return {"bars": 0, "missing_archive": 1}
        agg = FlowAggregator(interval, start_proven=True)  # file starts at 00:00:00
        agg.extend(trades)
        bars = agg.flush_all()
        # The day file ends at midnight; the final bar is complete if ids were contiguous.
        if bars:
            bars[-1].complete = bars[-1].contiguous
        with session_scope(self._factory) as s:
            n = write_flow_bars(
                s, bars, exchange=self.exchange, symbol=self.symbol, interval=interval.value
            )
            if agg.gaps_detected:
                record_data_quality_event(
                    s,
                    "aggtrade_id_gap",
                    source="archive",
                    symbol=self.symbol,
                    details={"day": day.isoformat(), "gaps": agg.gaps_detected},
                )
        return {"bars": n, "gaps": agg.gaps_detected, "missing_archive": 0}

    def repair_flow_rest(
        self,
        start_ms: int,
        end_ms: int,
        interval: Timeframe = Timeframe.M1,
        max_pages: int = 2000,
    ) -> dict[str, int]:
        """Rebuild flow bars for [start_ms, end_ms) from REST aggTrades (fromId paging)."""
        start_ms = floor_to_timeframe(start_ms, interval)
        # startTime is inclusive and on a bucket boundary, so the first bucket is whole.
        agg = FlowAggregator(interval, start_proven=True)
        page = self._client.fetch_agg_trades(start_ms=start_ms, limit=1000)
        pages = 1
        reached_end = False
        while page:
            for t in page:
                if t.ts_ms >= end_ms:
                    reached_end = True
                    page = []
                    break
                agg.add(t)
            else:
                if pages >= max_pages:
                    break
                page = self._client.fetch_agg_trades(from_id=page[-1].agg_id + 1, limit=1000)
                pages += 1
                continue
        # Bars before end_ms whose end was proven are complete; the rest stay incomplete.
        bars = agg.flush_all()
        # Without a trade at/after end_ms (e.g. page limit hit), the last bar's end is
        # unproven and only earlier, already-closed bars count as complete.
        for b in bars:
            if not b.contiguous:
                continue
            if b.bucket_start_ms + interval.ms <= end_ms and (reached_end or b is not bars[-1]):
                b.complete = True
        with session_scope(self._factory) as s:
            n = write_flow_bars(
                s, bars, exchange=self.exchange, symbol=self.symbol, interval=interval.value
            )
        return {"bars": n, "pages": pages, "gaps": agg.gaps_detected}
