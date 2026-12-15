"""Append-only forward ledger on disk.

Everything the experiment observes is written under ``ForwardConfig.ledger_dir``:

* ``freeze.json``      - written once by ``forward-freeze``; never rewritten.
* ``candles_4h.csv``   - 4h candles: warm-up history (``provenance=warmup``) and forward
                         bars (``provenance=forward``).
* ``candles_15m.csv``  - 15m candles from the forward start (all ``forward``).
* ``decisions.jsonl``  - one row per closed forward 4h bar: the frozen rule's output,
                         including every NO TRADE / hold decision.
* ``runs.jsonl``       - one row per ``forward-step`` run with monitoring stats.
* ``fills.jsonl``      - paper fills and rejected paper orders (with reasons).
* ``events.jsonl``     - data-quality and risk events (revisions, gaps, halts).
* ``paper_state.json`` - current paper account; written atomically after the fills.

JSONL files are only ever appended to. The state file is replaced atomically
(write-then-rename) so a crash leaves either the old or the new state, never half.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Candle
from cryptoquant.indicators.frames import candles_to_frame

CANDLE_FIELDS = (
    "open_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "provenance",
)


class Ledger:
    def __init__(self, root: Path) -> None:
        self.root = root

    # ------------------------------------------------------------------ paths
    def path(self, name: str) -> Path:
        return self.root / name

    @property
    def freeze_path(self) -> Path:
        return self.path("freeze.json")

    @property
    def state_path(self) -> Path:
        return self.path("paper_state.json")

    def candle_path(self, tf: Timeframe) -> Path:
        return self.path(f"candles_{tf.value}.csv")

    # ------------------------------------------------------------------ json
    def read_json(self, name: str) -> dict[str, Any] | None:
        p = self.path(name)
        if not p.exists():
            return None
        data: dict[str, Any] = json.loads(p.read_text())
        return data

    def write_json_atomic(self, name: str, data: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(name)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, p)

    def append(self, name: str, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path(name).open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
        return len(rows)

    def read_jsonl(self, name: str) -> list[dict[str, Any]]:
        p = self.path(name)
        if not p.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in p.read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    # ------------------------------------------------------------------ candles
    def read_candles(self, tf: Timeframe) -> list[dict[str, Any]]:
        p = self.candle_path(tf)
        if not p.exists():
            return []
        rows: list[dict[str, Any]] = []
        with p.open(newline="") as fh:
            for r in csv.DictReader(fh):
                rows.append(_parse_candle_row(r))
        return rows

    def append_candles(self, tf: Timeframe, candles: list[Candle], provenance: str) -> int:
        if not candles:
            return 0
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.candle_path(tf)
        new = not p.exists()
        with p.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(CANDLE_FIELDS)
            for c in candles:
                w.writerow([_fmt(getattr(c, f)) for f in CANDLE_FIELDS[:-1]] + [provenance])
        return len(candles)


def _fmt(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _parse_candle_row(r: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in CANDLE_FIELDS:
        v = r.get(k, "")
        if k == "provenance":
            out[k] = v
        elif k in ("open_time_ms", "trade_count"):
            out[k] = int(v) if v != "" else None
        else:
            out[k] = float(v) if v != "" else None
    return out


def candle_values(c: Candle) -> tuple[float, ...]:
    """Fields compared to detect an upstream revision of an already stored bar."""
    return (c.open, c.high, c.low, c.close, c.volume)


def row_values(r: dict[str, Any]) -> tuple[float, ...]:
    return (r["open"], r["high"], r["low"], r["close"], r["volume"])


def ledger_frame(ledger: Ledger, tf: Timeframe, provenance: str | None = None) -> pd.DataFrame:
    """Stored candles as a frame (through the fingerprinted ``candles_to_frame``, which
    rejects duplicates and disorder). ``provenance`` filters warmup/forward rows."""
    rows = [r for r in ledger.read_candles(tf) if provenance in (None, r["provenance"])]
    return candles_to_frame([SimpleNamespace(**r) for r in rows])
