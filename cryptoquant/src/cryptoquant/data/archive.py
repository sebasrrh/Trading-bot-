"""Bulk historical archives from data.binance.vision (official Binance public data).

Layout (github.com/binance/binance-public-data, verified on real files):
  {base}/data/spot/{monthly|daily}/klines/{SYMBOL}/{interval}/{SYMBOL}-{interval}-{YYYY-MM[-DD]}.zip
  {base}/data/spot/{monthly|daily}/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{YYYY-MM[-DD]}.zip
Each zip has a ``.CHECKSUM`` file holding its SHA-256. CSVs have no header. Timestamps
are microseconds from 2025-01-01 onward, milliseconds before.
Daily files appear the next day; monthly files after the month ends (README: first Monday).

Every downloaded zip is verified against its checksum before it is parsed. A mismatch is
an error, never a warning.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import requests

from cryptoquant.core.errors import CryptoQuantError, DataValidationError
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Candle
from cryptoquant.data.parsing import (
    AggTrade,
    is_outage_placeholder,
    kline_close_time_anomaly,
    parse_agg_trade_csv_row,
    parse_kline_row,
)
from cryptoquant.data.retry import RetryPolicy, call_with_retry

log = logging.getLogger(__name__)


class ChecksumMismatchError(DataValidationError):
    pass


@dataclass(slots=True)
class ArchiveCandles:
    filename: str
    candles: list[Candle] = field(default_factory=list)
    rejected: list[dict[str, object]] = field(default_factory=list)
    anomalies: list[dict[str, object]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ArchiveFile:
    kind: str  # "klines" | "aggTrades"
    period: str  # "monthly" | "daily"
    symbol_id: str
    label: str  # "2024-12" or "2026-12-01"
    timeframe: Timeframe | None = None

    @property
    def filename(self) -> str:
        if self.kind == "klines":
            assert self.timeframe is not None
            return f"{self.symbol_id}-{self.timeframe.value}-{self.label}.zip"
        return f"{self.symbol_id}-aggTrades-{self.label}.zip"

    def path(self) -> str:
        sub = f"{self.timeframe.value}/" if self.kind == "klines" and self.timeframe else ""
        return f"data/spot/{self.period}/{self.kind}/{self.symbol_id}/{sub}{self.filename}"


def monthly_klines(symbol_id: str, tf: Timeframe, year: int, month: int) -> ArchiveFile:
    return ArchiveFile("klines", "monthly", symbol_id, f"{year:04d}-{month:02d}", tf)


def daily_klines(symbol_id: str, tf: Timeframe, day: date) -> ArchiveFile:
    return ArchiveFile("klines", "daily", symbol_id, day.isoformat(), tf)


def daily_agg_trades(symbol_id: str, day: date) -> ArchiveFile:
    return ArchiveFile("aggTrades", "daily", symbol_id, day.isoformat())


class BinanceArchive:
    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        *,
        policy: RetryPolicy | None = None,
        session: requests.Session | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._cache = cache_dir
        self._policy = policy or RetryPolicy()
        self._http = session or requests.Session()  # honours HTTPS_PROXY by default
        self._timeout = timeout_s

    def _get(self, url: str) -> bytes | None:
        """GET with retries on transport errors / 5xx / 429. 404 => None (not published)."""

        def once() -> bytes | None:
            resp = self._http.get(url, timeout=self._timeout)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                raise ConnectionError(f"HTTP {resp.status_code} for {url}")
            resp.raise_for_status()
            return resp.content

        return call_with_retry(once, policy=self._policy, what=f"archive {url}")

    def fetch(self, f: ArchiveFile) -> bytes | None:
        """Return verified zip bytes, from cache if present. None if not published."""
        local = self._cache / f.path()
        if local.exists():
            return local.read_bytes()
        url = f"{self._base}/{f.path()}"
        checksum_raw = self._get(url + ".CHECKSUM")
        if checksum_raw is None:
            return None
        expected = checksum_raw.decode().split()[0].strip().lower()
        blob = self._get(url)
        if blob is None:
            return None
        actual = hashlib.sha256(blob).hexdigest()
        if actual != expected:
            raise ChecksumMismatchError(f"{f.filename}: sha256 {actual} != published {expected}")
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(local)
        return blob

    @staticmethod
    def _csv_rows(blob: bytes) -> Iterator[list[str]]:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if len(names) != 1:
                raise CryptoQuantError(f"expected one CSV in archive, found {names}")
            with zf.open(names[0]) as fh:
                for row in csv.reader(io.TextIOWrapper(fh, encoding="utf-8")):
                    if not row:
                        continue
                    if not row[0].strip().isdigit():  # tolerate a header line
                        continue
                    yield row

    def candles(self, f: ArchiveFile, *, exchange: str, symbol: str) -> ArchiveCandles | None:
        """Parse a verified klines file row by row.

        One bad row never discards the file: invalid rows are rejected individually and
        reported; rows with a 1 ms close-time quirk are kept and reported as anomalies.
        """
        if f.kind != "klines" or f.timeframe is None:
            raise ValueError("not a klines archive")
        blob = self.fetch(f)
        if blob is None:
            return None
        out = ArchiveCandles(f.filename)
        for r in self._csv_rows(blob):
            if is_outage_placeholder(r):
                out.rejected.append({"row": r[:9], "reason": "outage_placeholder"})
                continue
            try:
                c = parse_kline_row(
                    r,
                    exchange=exchange,
                    symbol=symbol,
                    timeframe=f.timeframe,
                    close_time_tolerance_ms=1,
                )
            except (DataValidationError, ValueError, IndexError) as exc:
                out.rejected.append({"row": r[:9], "reason": str(exc)})
                continue
            note = kline_close_time_anomaly(r, f.timeframe)
            if note:
                out.anomalies.append({"open_time_ms": c.open_time_ms, "reason": note})
            out.candles.append(c)
        return out

    def agg_trades(self, f: ArchiveFile) -> Iterator[AggTrade] | None:
        if f.kind != "aggTrades":
            raise ValueError("not an aggTrades archive")
        blob = self.fetch(f)
        if blob is None:
            return None
        return (parse_agg_trade_csv_row(r) for r in self._csv_rows(blob))
