"""Data freshness and reliability assessment: the gate before any trading decision.

``assess`` answers: is the stored data complete, current and trustworthy enough to act
on *right now*? If not, it returns the rejection codes that force NO_TRADE.

Checks per timeframe:
  * staleness: newest stored closed candle vs the newest that should exist now
  * history:   at least ``min_history_bars`` bars in the lookback window
  * gaps:      unexplained gaps in the lookback window (exchange-confirmed gaps are
               reported, not treated as our failure, but too many still block)
Global checks: clock offset vs exchange time, order-book age (when supplied).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe, last_closed_open_time, ms_to_dt
from cryptoquant.core.types import RejectionCode
from cryptoquant.data.history import Gap, find_gaps
from cryptoquant.db.repository import candle_open_times, get_state


@dataclass(slots=True)
class TimeframeQuality:
    timeframe: str
    expected_last_open: str
    stored_last_open: str | None
    lag_bars: float | None
    bars_in_lookback: int
    required_bars: int
    unexplained_gap_bars: int
    confirmed_gap_bars: int
    fresh: bool
    complete: bool


@dataclass(slots=True)
class DataQualityReport:
    assessed_at: str
    ok: bool
    rejection_codes: list[str]
    reasons: list[str]
    clock_offset_ms: int | None
    orderbook_age_ms: int | None
    timeframes: list[TimeframeQuality] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bars_in(gaps: list[Gap]) -> int:
    return sum(g.missing_bars for g in gaps)


def assess(
    session: Session,
    cfg: AppConfig,
    now_ms: int,
    *,
    timeframes: tuple[Timeframe, ...] | None = None,
    clock_offset_ms: int | None = None,
    clock_uncertainty_ms: int = 0,
    orderbook_ts_ms: int | None = None,
    require_orderbook: bool = False,
    max_confirmed_gap_fraction: float = 0.01,
) -> DataQualityReport:
    symbol = cfg.market.symbol
    grace = int(cfg.data.candle_close_grace_seconds * 1000)
    need = cfg.data.min_history_bars
    codes: set[RejectionCode] = set()
    reasons: list[str] = []
    out: list[TimeframeQuality] = []

    for tf in timeframes or cfg.market.timeframes:
        expected_last = last_closed_open_time(now_ms, tf, grace)
        window_start = expected_last - (need - 1) * tf.ms
        have = candle_open_times(session, symbol, tf, window_start, expected_last)
        last = have[-1] if have else None
        lag = None if last is None else (expected_last - last) / tf.ms
        fresh = lag is not None and lag <= cfg.data.max_missing_recent_bars
        gaps = find_gaps(have, window_start, expected_last, tf) if have else []
        # Trailing gap (most recent bars missing) is staleness, not a hole.
        inner = [g for g in gaps if g.end_ms < (last or 0)]
        confirmed_raw = (get_state(session, f"confirmed_gaps:{symbol}:{tf.value}") or {}).get(
            "gaps", []
        )
        confirmed = {(int(a), int(b)) for a, b in confirmed_raw}
        unexplained = [g for g in inner if (g.start_ms, g.end_ms) not in confirmed]
        confirmed_in = [g for g in inner if (g.start_ms, g.end_ms) in confirmed]
        complete = (
            not unexplained and _bars_in(confirmed_in) <= max_confirmed_gap_fraction * need
        )

        if last is None or not fresh:
            codes.add(RejectionCode.DATA_STALE)
            reasons.append(
                f"{tf}: newest closed candle "
                + ("missing" if last is None else f"{lag:.0f} bar(s) behind")
            )
        # Bars the exchange never produced (confirmed gaps) still count as covered.
        covered = len(have) + _bars_in(confirmed_in)
        if covered < need:
            codes.add(RejectionCode.INSUFFICIENT_HISTORY)
            reasons.append(f"{tf}: {covered}/{need} bars in lookback")
        if not complete:
            codes.add(RejectionCode.DATA_INCOMPLETE)
            reasons.append(
                f"{tf}: {_bars_in(unexplained)} unexplained and "
                f"{_bars_in(confirmed_in)} exchange-confirmed missing bars in lookback"
            )
        out.append(
            TimeframeQuality(
                timeframe=tf.value,
                expected_last_open=ms_to_dt(expected_last).isoformat(),
                stored_last_open=None if last is None else ms_to_dt(last).isoformat(),
                lag_bars=lag,
                bars_in_lookback=len(have),
                required_bars=need,
                unexplained_gap_bars=_bars_in(unexplained),
                confirmed_gap_bars=_bars_in(confirmed_in),
                fresh=fresh,
                complete=complete,
            )
        )

    if clock_offset_ms is not None:
        # Only flag skew that exceeds the measurement uncertainty (half the round trip).
        if abs(clock_offset_ms) - clock_uncertainty_ms > cfg.data.max_clock_offset_ms:
            codes.add(RejectionCode.CLOCK_SKEW)
            reasons.append(f"clock offset {clock_offset_ms} ms vs exchange")

    ob_age = None if orderbook_ts_ms is None else now_ms - orderbook_ts_ms
    if require_orderbook and (
        ob_age is None or ob_age > cfg.data.orderbook_max_age_seconds * 1000
    ):
        codes.add(RejectionCode.DATA_STALE)
        reasons.append("order book " + ("missing" if ob_age is None else f"{ob_age} ms old"))

    return DataQualityReport(
        assessed_at=ms_to_dt(now_ms).isoformat(),
        ok=not codes,
        rejection_codes=sorted(c.value for c in codes),
        reasons=reasons,
        clock_offset_ms=clock_offset_ms,
        orderbook_age_ms=ob_age,
        timeframes=out,
    )
