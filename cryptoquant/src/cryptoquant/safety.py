"""Execution safety gate: the single place that decides whether orders may exist at all.

Layers (all must pass; any failure HALTS trading, it never "falls back" to something):

1. Environment flags. Paper is the default. ``PAPER_TRADING`` and
   ``LIVE_TRADING_ENABLED`` both true is ambiguous and halts; both false halts.
2. Kill switch file. Its presence halts trading and survives restarts.
3. Live mode would further require credentials, an exact confirmation phrase, an
   implemented live adapter AND a per-order manual confirmation. The live adapter
   is deliberately not implemented in this build, so live mode always halts.

The risk engine (Phase 7) halts trading at runtime through ``engage_kill_switch``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import StrEnum

from cryptoquant.config import AppConfig
from cryptoquant.core.errors import LiveTradingBlockedError, TradingHaltedError
from cryptoquant.core.timeutils import ms_to_dt, utc_now_ms

log = logging.getLogger(__name__)

LIVE_CONFIRMATION_PHRASE = "I UNDERSTAND THIS TRADES REAL MONEY"
# Flipping this requires writing and reviewing a live execution adapter. Do not
# change it on its own: there is nothing behind it.
LIVE_EXECUTION_IMPLEMENTED = False


class ExecutionMode(StrEnum):
    PAPER = "paper"
    LIVE = "live"
    HALTED = "halted"


@dataclass(frozen=True, slots=True)
class SafetyStatus:
    mode: ExecutionMode
    trading_allowed: bool
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]


def evaluate_safety(cfg: AppConfig) -> SafetyStatus:
    env = cfg.env
    reasons: list[str] = []
    warnings: list[str] = []
    requested = ExecutionMode.HALTED

    if env.paper_trading and env.live_trading_enabled:
        reasons.append("PAPER_TRADING and LIVE_TRADING_ENABLED are both true (ambiguous)")
    elif not env.paper_trading and not env.live_trading_enabled:
        reasons.append("neither PAPER_TRADING nor LIVE_TRADING_ENABLED is true")
    elif env.paper_trading:
        requested = ExecutionMode.PAPER
        if env.binance_api_key or env.binance_api_secret:
            warnings.append(
                "exchange credentials are set but are never used in paper mode; "
                "remove them from the environment"
            )
    else:
        requested = ExecutionMode.LIVE
        if not LIVE_EXECUTION_IMPLEMENTED:
            reasons.append("live execution is not implemented in this build")
        confirmation = env.live_trading_confirmation
        if confirmation is None or confirmation.get_secret_value() != LIVE_CONFIRMATION_PHRASE:
            reasons.append("LIVE_TRADING_CONFIRMATION is missing or incorrect")
        if not env.has_exchange_credentials:
            reasons.append("live trading requires exchange credentials")

    kill = cfg.paths.kill_switch_path
    if kill.exists():
        reasons.append(f"kill switch engaged ({kill}): {_read_kill_reason(cfg)}")

    if reasons:
        return SafetyStatus(ExecutionMode.HALTED, False, tuple(reasons), tuple(warnings))
    return SafetyStatus(requested, True, (), tuple(warnings))


class OrderGuard:
    """Every simulated or real order passes through here immediately before submission.

    The guard re-evaluates safety on each call, so a kill switch engaged mid-session
    takes effect on the very next order.
    """

    def __init__(self, cfg: AppConfig) -> None:
        self._cfg = cfg

    def check_paper_order(self) -> None:
        status = evaluate_safety(self._cfg)
        if not status.trading_allowed or status.mode is not ExecutionMode.PAPER:
            raise TradingHaltedError(f"paper order refused: {'; '.join(status.reasons)}")

    def check_live_order(self, manual_confirmation: str | None) -> None:
        """Always raises in this build. Kept so the contract exists from day one."""
        status = evaluate_safety(self._cfg)
        problems = list(status.reasons)
        if status.mode is not ExecutionMode.LIVE:
            problems.append(f"execution mode is {status.mode}, not live")
        if not LIVE_EXECUTION_IMPLEMENTED:
            problems.append("live execution is not implemented in this build")
        if manual_confirmation != LIVE_CONFIRMATION_PHRASE:
            problems.append("per-order manual confirmation missing")
        log.critical("live order attempt blocked", extra={"problems": problems})
        raise LiveTradingBlockedError("; ".join(dict.fromkeys(problems)))


def engage_kill_switch(cfg: AppConfig, reason: str) -> None:
    """Halt all trading persistently. Removing it is a deliberate manual act."""
    path = cfg.paths.kill_switch_path
    path.parent.mkdir(parents=True, exist_ok=True)
    now = utc_now_ms()
    payload = {"reason": reason, "engaged_at_ms": now, "engaged_at": ms_to_dt(now).isoformat()}
    path.write_text(json.dumps(payload), encoding="utf-8")
    log.critical("kill switch engaged", extra={"reason": reason, "path": str(path)})


def release_kill_switch(cfg: AppConfig) -> bool:
    path = cfg.paths.kill_switch_path
    if not path.exists():
        return False
    path.unlink()
    log.warning("kill switch released", extra={"path": str(path)})
    return True


def _read_kill_reason(cfg: AppConfig) -> str:
    try:
        data = json.loads(cfg.paths.kill_switch_path.read_text(encoding="utf-8"))
        return str(data.get("reason", "no reason recorded"))
    except (OSError, ValueError):
        return "unreadable kill switch file (still treated as engaged)"
