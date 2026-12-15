"""Paper risk gate: the limits in ``RiskConfig`` that apply to a strategy without a stop.

The risk gate has absolute authority over paper entries. It never blocks an exit, never
sizes up to an exchange minimum, and never allows a second position, leverage or a
short. Checks that need a planned stop distance (risk-per-trade sizing, minimum
reward-to-risk, abnormal loss in R multiples) cannot apply to a stopless rule; they are
reported as not applicable instead of being approximated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from cryptoquant.config import RiskConfig

DAY_MS = 86_400_000

NOT_APPLICABLE_WITHOUT_STOP = (
    "risk_per_trade_pct (sizing needs a stop distance)",
    "min_reward_to_risk (no target or stop)",
    "abnormal_loss_r_multiple (no planned risk R)",
    "trailing_stop (would change the frozen strategy)",
)


@dataclass
class RiskState:
    peak_equity: float
    day_start_ms: int
    day_start_equity: float
    consecutive_losses: int = 0
    cooldown_until_ms: int = 0
    halted: bool = False
    halt_reason: str = ""

    @classmethod
    def initial(cls, equity: float, now_ms: int) -> RiskState:
        return cls(
            peak_equity=equity, day_start_ms=now_ms // DAY_MS * DAY_MS, day_start_equity=equity
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RiskState:
        return cls(**d)


class PaperRiskGate:
    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg

    def mark(self, state: RiskState, equity: float, now_ms: int) -> list[str]:
        """Update peak, day and drawdown state. Returns events (e.g. a new halt)."""
        events: list[str] = []
        day = now_ms // DAY_MS * DAY_MS
        if day != state.day_start_ms:
            state.day_start_ms = day
            state.day_start_equity = equity
        state.peak_equity = max(state.peak_equity, equity)
        dd = equity / state.peak_equity - 1.0
        if not state.halted and dd <= -self.cfg.max_drawdown_pct / 100.0:
            state.halted = True
            state.halt_reason = f"drawdown {dd:.2%} beyond -{self.cfg.max_drawdown_pct}%"
            events.append("drawdown_halt")
        return events

    def entry_vetoes(self, state: RiskState, equity: float, now_ms: int) -> list[str]:
        reasons: list[str] = []
        if state.halted:
            reasons.append("drawdown_halt")
        day_ret = equity / state.day_start_equity - 1.0 if state.day_start_equity > 0 else 0.0
        if day_ret <= -self.cfg.max_daily_loss_pct / 100.0:
            reasons.append("daily_loss_limit")
        if now_ms < state.cooldown_until_ms:
            reasons.append("loss_streak_cooldown")
        return reasons

    def max_notional(self, equity: float, fee_rate: float) -> float:
        """All equity at most (max_exposure_pct, no leverage), fee included."""
        return equity * self.cfg.max_exposure_pct / 100.0 / (1.0 + fee_rate)

    def record_exit(self, state: RiskState, pnl: float, now_ms: int) -> None:
        if pnl < 0:
            state.consecutive_losses += 1
            if state.consecutive_losses >= self.cfg.max_consecutive_losses:
                state.cooldown_until_ms = now_ms + self.cfg.cooldown_minutes * 60_000
                state.consecutive_losses = 0
        else:
            state.consecutive_losses = 0
