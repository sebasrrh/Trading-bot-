"""Parse and validate the ledger files of a snapshot.

Nothing is repaired or invented. Each JSONL row is parsed independently; a row that does
not parse, lacks a required field, has a wrongly typed field, or repeats a key already
seen is kept out of the analytics and reported as an *issue* (file, line, reason), so the
dashboard shows exactly what is wrong instead of silently dropping it.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cqdash.sources import TEST_MARKER

NUM = (int, float)

# field -> accepted types. Only what the dashboard relies on; extra fields are kept.
REQUIRED: dict[str, dict[str, tuple[type, ...]]] = {
    "decisions.jsonl": {
        "bar_open_ms": (int,),
        "decision_at_ms": (int,),
        "recorded_at_ms": (int,),
        "record_delay_ms": (int,),
        "close": NUM,
        "ema_fast": NUM,
        "ema_slow": NUM,
        "state_long": (bool,),
        "action": (str,),
    },
    "fills.jsonl": {
        "fill_id": (int,),
        "kind": (str,),
        "status": (str,),
        "decision_at_ms": (int,),
        "executed_at_ms": (int,),
        "delay_ms": (int,),
        "reasons": (list,),
    },
    "runs.jsonl": {"run_at_ms": (int,), "status": (str,)},
    "ops.jsonl": {"type": (str,), "status": (str,), "slot_close_ms": (int,)},
    "events.jsonl": {"at_ms": (int,), "type": (str,)},
}
FILLED_REQUIRED: dict[str, tuple[type, ...]] = {
    "qty": NUM,
    "fill_price": NUM,
    "gross_quote": NUM,
    "fee_quote": NUM,
    "quote_total": NUM,
}
UNIQUE_KEY = {"decisions.jsonl": "bar_open_ms", "fills.jsonl": "fill_id"}
CANDLE_FIELDS = ("open_time_ms", "open", "high", "low", "close", "volume", "provenance")
ENUMS = {
    ("decisions.jsonl", "action"): {"enter", "exit", "hold_long", "no_trade"},
    ("fills.jsonl", "kind"): {"entry", "exit"},
    ("fills.jsonl", "status"): {"filled", "rejected"},
}


@dataclass
class Issue:
    file: str
    line: int | None
    severity: str  # "error" | "warning"
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass
class Records:
    freeze: dict[str, Any] | None = None
    paper_state: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    decisions: list[dict[str, Any]] = field(default_factory=list)
    fills: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    ops: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    candles: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    test_marker: bool = False
    issues: list[Issue] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def ledger_class(self) -> str:
        """``test`` when the TEST_LEDGER marker is present, else ``forward`` when a freeze
        exists. Row-level ``provenance`` is NOT used: the frozen step writes
        ``provenance=forward`` on the test branch too."""
        if self.test_marker:
            return "test"
        return "forward" if self.freeze is not None else "unknown"


def _type_ok(v: Any, types: tuple[type, ...]) -> bool:
    if isinstance(v, bool) and bool not in types:
        return False  # bool is an int subclass; never accept it as a number
    if isinstance(v, float) and not math.isfinite(v):
        return False
    return isinstance(v, types)


def _validate(name: str, row: Any, lineno: int, issues: list[Issue]) -> bool:
    if not isinstance(row, dict):
        issues.append(Issue(name, lineno, "error", "row is not a JSON object"))
        return False
    req = dict(REQUIRED.get(name, {}))
    if name == "fills.jsonl" and row.get("status") == "filled":
        req.update(FILLED_REQUIRED)
    for key, types in req.items():
        if key not in row or row[key] is None:
            issues.append(Issue(name, lineno, "error", f"missing field {key!r}"))
            return False
        if not _type_ok(row[key], types):
            issues.append(
                Issue(name, lineno, "error", f"field {key!r} has invalid value {row[key]!r}")
            )
            return False
    for (fname, key), allowed in ENUMS.items():
        if fname == name and row.get(key) not in allowed:
            issues.append(
                Issue(
                    name,
                    lineno,
                    "error",
                    f"field {key!r} = {row.get(key)!r} not in {sorted(allowed)}",
                )
            )
            return False
    return True


def parse_jsonl(
    name: str, data: bytes, issues: list[Issue]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    seen: set[Any] = set()
    stats = {"lines": 0, "valid": 0, "invalid": 0, "duplicates": 0}
    key = UNIQUE_KEY.get(name)
    text = data.decode("utf-8", "replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    elif lines:
        issues.append(
            Issue(
                name, len(lines), "error", "last line is not newline-terminated (truncated write)"
            )
        )
    prev_key: Any = None
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        stats["lines"] += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(Issue(name, i, "error", f"invalid JSON: {exc.msg}"))
            stats["invalid"] += 1
            continue
        if not _validate(name, row, i, issues):
            stats["invalid"] += 1
            continue
        if key is not None:
            k = row[key]
            if k in seen:
                issues.append(
                    Issue(name, i, "error", f"duplicate {key}={k}: kept the first occurrence")
                )
                stats["duplicates"] += 1
                continue
            if prev_key is not None and k < prev_key:
                issues.append(Issue(name, i, "warning", f"{key}={k} is out of order"))
            seen.add(k)
            prev_key = k
        row["_line"] = i
        rows.append(row)
        stats["valid"] += 1
    return rows, stats


def parse_candles(
    name: str, data: bytes, issues: list[Issue]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"lines": 0, "valid": 0, "invalid": 0, "duplicates": 0}
    reader = csv.DictReader(io.StringIO(data.decode("utf-8", "replace")))
    missing = [f for f in CANDLE_FIELDS if f not in (reader.fieldnames or [])]
    if missing:
        issues.append(Issue(name, 1, "error", f"missing columns {missing}"))
        return [], stats
    rows: list[dict[str, Any]] = []
    last = None
    for i, r in enumerate(reader, start=2):
        stats["lines"] += 1
        try:
            row = {
                "open_time_ms": int(r["open_time_ms"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
                "provenance": r["provenance"],
            }
        except (TypeError, ValueError):
            issues.append(Issue(name, i, "error", "unparseable candle row"))
            stats["invalid"] += 1
            continue
        if not all(math.isfinite(row[k]) for k in ("open", "high", "low", "close", "volume")):
            issues.append(Issue(name, i, "error", "non-finite price or volume"))
            stats["invalid"] += 1
            continue
        if last is not None and row["open_time_ms"] <= last:
            kind = "duplicate" if row["open_time_ms"] == last else "out-of-order"
            issues.append(
                Issue(name, i, "error", f"{kind} candle open_time_ms={row['open_time_ms']}")
            )
            stats["duplicates" if kind == "duplicate" else "invalid"] += 1
            continue
        if not (
            row["low"] <= min(row["open"], row["close"])
            and row["high"] >= max(row["open"], row["close"])
        ):
            issues.append(Issue(name, i, "warning", "OHLC values are inconsistent"))
        last = row["open_time_ms"]
        rows.append(row)
        stats["valid"] += 1
    return rows, stats


def _json(path: Path, issues: list[Issue]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        v = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        issues.append(Issue(path.name, None, "error", f"invalid JSON: {exc}"))
        return None
    if not isinstance(v, dict):
        issues.append(Issue(path.name, None, "error", "not a JSON object"))
        return None
    return v


def load_records(root: Path) -> Records:
    rec = Records(test_marker=(root / TEST_MARKER).exists())
    rec.freeze = _json(root / "freeze.json", rec.issues)
    rec.paper_state = _json(root / "paper_state.json", rec.issues)
    rec.report = _json(root / "report.json", rec.issues)
    if rec.freeze is None:
        rec.issues.append(
            Issue("freeze.json", None, "error", "no freeze record: not a forward ledger")
        )
    for name in REQUIRED:
        p = root / name
        if not p.exists():
            rec.counts[name] = {"lines": 0, "valid": 0, "invalid": 0, "duplicates": 0}
            continue
        rows, stats = parse_jsonl(name, p.read_bytes(), rec.issues)
        rec.counts[name] = stats
        setattr(rec, name.split(".")[0], rows)
    for tf in ("4h", "15m"):
        name = f"candles_{tf}.csv"
        p = root / name
        if p.exists():
            rows, stats = parse_candles(name, p.read_bytes(), rec.issues)
        else:
            rows, stats = [], {"lines": 0, "valid": 0, "invalid": 0, "duplicates": 0}
        rec.candles[tf] = rows
        rec.counts[name] = stats
    return rec
