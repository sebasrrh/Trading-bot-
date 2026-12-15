"""Strategy interface, reproducible identity and per-bar explanations."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import pandas as pd

from cryptoquant.config import IndicatorConfig, RegimeConfig
from cryptoquant.core.types import Regime

# A row whose required inputs are NaN cannot be evaluated: it is blocked, not FLAT by
# accident of NaN comparisons evaluating to False.
BLOCK_NONE = ""
BLOCK_INSUFFICIENT_DATA = "insufficient_data"
BLOCK_DATA_GAP = "data_gap"
BLOCK_REGIME = "regime_not_allowed"
GAP_COLUMNS = ("gap_in_window", "h1_gap_in_window", "h4_gap_in_window")

_MIRROR = {
    Regime.STRONG_BULLISH.value: Regime.STRONG_BEARISH.value,
    Regime.WEAK_BULLISH.value: Regime.WEAK_BEARISH.value,
    Regime.STRONG_BEARISH.value: Regime.STRONG_BULLISH.value,
    Regime.WEAK_BEARISH.value: Regime.WEAK_BULLISH.value,
}


def mirror_regimes(regimes: tuple[str, ...]) -> tuple[str, ...]:
    """Bullish <-> bearish; other regimes map to themselves."""
    return tuple(_MIRROR.get(r, r) for r in regimes)


@dataclass(frozen=True)
class Condition:
    """One named rule. ``long``/``short`` are the column names in the signal frame."""

    name: str
    description: str


class Strategy(ABC):
    """A rule-based strategy evaluated over a whole decision frame at once.

    ``evaluate`` returns a frame aligned with the input containing:

    * ``long_<cond>`` / ``short_<cond>`` boolean condition columns,
    * ``long_signal`` / ``short_signal`` (all conditions true and not blocked),
    * ``long_blocked`` / ``short_blocked`` reason strings ("" when not blocked),
    * ``long_entry`` / ``short_entry`` entry type, if the strategy has one.

    SHORT columns are research output only. The system is spot-only and no component
    may turn a SHORT signal into an order.
    """

    name: ClassVar[str]
    version: ClassVar[str]
    conditions: ClassVar[tuple[Condition, ...]]
    required_columns: ClassVar[tuple[str, ...]]

    def __init__(self, params: Any, indicators: IndicatorConfig, regime: RegimeConfig) -> None:
        self.params = params
        self.indicators = indicators
        self.regime_cfg = regime

    @property
    def config_hash(self) -> str:
        """Stable 16-hex-digit identity of name, version and every parameter."""
        payload = {
            "name": self.name,
            "version": self.version,
            "params": self.params.model_dump(mode="json"),
            "indicators": self.indicators.model_dump(mode="json"),
            "regime": self.regime_cfg.model_dump(mode="json"),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @property
    def strategy_id(self) -> str:
        return f"{self.name}@{self.version}#{self.config_hash}"

    @abstractmethod
    def _conditions(self, frame: pd.DataFrame, side: str) -> dict[str, pd.Series]:
        """Boolean series per condition name for ``side`` in {"long", "short"}."""

    def _entry(self, frame: pd.DataFrame, side: str) -> pd.Series | None:
        return None

    def evaluate(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.required_columns if c not in frame.columns]
        if missing:
            raise ValueError(f"{self.name}: decision frame lacks columns {missing}")
        out = pd.DataFrame(index=frame.index)
        insufficient = frame[list(self.required_columns)].isna().any(axis=1)
        gap = pd.Series(False, index=frame.index)
        for col in GAP_COLUMNS:
            if col in frame.columns:
                gap |= frame[col] == 1.0
        for side in ("long", "short"):
            conds = self._conditions(frame, side)
            names = [c.name for c in self.conditions]
            if list(conds) != names:
                raise AssertionError(f"{self.name}: condition set mismatch {list(conds)}")
            for cname, series in conds.items():
                out[f"{side}_{cname}"] = series.fillna(False).astype(bool)
            all_true = out[[f"{side}_{n}" for n in names]].all(axis=1)
            blocked = pd.Series(BLOCK_NONE, index=frame.index, dtype=object)
            # Precedence (last assignment wins): missing inputs > data gap > regime.
            blocked[~out[f"{side}_regime"]] = BLOCK_REGIME
            blocked[gap] = BLOCK_DATA_GAP
            blocked[insufficient] = BLOCK_INSUFFICIENT_DATA
            out[f"{side}_blocked"] = blocked
            out[f"{side}_signal"] = all_true & (blocked == BLOCK_NONE)
            entry = self._entry(frame, side)
            if entry is not None:
                out[f"{side}_entry"] = entry.where(out[f"{side}_signal"], "")
        return out

    def explain(
        self, frame: pd.DataFrame, signals: pd.DataFrame, row: int, side: str = "long"
    ) -> dict[str, Any]:
        """Supporting and contradictory conditions for one bar (for decision logs)."""
        rec = signals.iloc[row]
        supporting = [c.name for c in self.conditions if bool(rec[f"{side}_{c.name}"])]
        contradicting = [c.name for c in self.conditions if not bool(rec[f"{side}_{c.name}"])]
        values = {
            c: (None if pd.isna(frame.iloc[row][c]) else float(frame.iloc[row][c]))
            for c in self.required_columns
            if c != "regime"
        }
        return {
            "strategy_id": self.strategy_id,
            "side": side,
            "open_time_ms": int(frame.iloc[row]["open_time_ms"]),
            "regime": str(frame.iloc[row]["regime"]) if "regime" in frame.columns else None,
            "signal": bool(rec[f"{side}_signal"]),
            "blocked": str(rec[f"{side}_blocked"]),
            "supporting": supporting,
            "contradicting": contradicting,
            "inputs": values,
        }
