"""Network adapters for the forward step, and the one-time freeze.

Only public market-data endpoints are used (REST klines/time, the depth/ticker/trade
WebSocket). No credentials are read and no order endpoint exists in this module.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe, floor_to_timeframe, utc_now_ms
from cryptoquant.core.types import Candle
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.forward.frozen import (
    H4,
    STRATEGY_NAME,
    STRATEGY_VERSION,
    experiment_config,
    fingerprint,
    initial_equity,
)
from cryptoquant.forward.ledger import Ledger
from cryptoquant.forward.step import Observation
from cryptoquant.microstructure.live import BookSession
from cryptoquant.risk.gate import NOT_APPLICABLE_WITHOUT_STOP

# EMA warm-up before the first forward bar. The slowest EMA (200) keeps a weight of
# (199/201)^1500 ~ 3e-7 on its seed after 1500 bars: the forward states do not depend
# on where the warm-up starts.
WARMUP_BARS_4H = 1500


class RestSource:
    def __init__(self, client: PublicMarketDataClient) -> None:
        self.client = client

    def closed_candles(self, tf: Timeframe, start_ms: int, end_ms: int) -> list[Candle]:
        return self.client.fetch_closed_candles(tf, start_ms, end_ms)

    def rejected_rows(self) -> list[dict[str, Any]]:
        return self.client.drain_rejected_rows()

    def clock(self) -> dict[str, Any] | None:
        try:
            c = self.client.clock_sync()
        except Exception as exc:
            return {"error": str(exc)}
        return {"offset_ms": c.offset_ms, "round_trip_ms": c.round_trip_ms}


class LiveBookObserver:
    """Watch the live book for ``seconds``, then ask the liquidity gate once."""

    def __init__(self, cfg: AppConfig, client: PublicMarketDataClient, seconds: float) -> None:
        self.cfg = cfg
        self.client = client
        self.seconds = seconds

    def observe(self, quote_notional: float) -> Observation:
        session = BookSession(self.cfg, self.client)
        at_check: dict[str, bool] = {"connected": False}

        async def main() -> dict[str, Any]:
            task = asyncio.create_task(session.run())
            await asyncio.sleep(self.seconds)
            verdict = session.check(quote_notional).as_dict()
            at_check["connected"] = session.stream.connected
            session.stop()
            await task
            return verdict

        started = utc_now_ms()
        try:
            verdict: dict[str, Any] | None = asyncio.run(main())
            error = None
        except Exception as exc:
            verdict, error = None, f"{type(exc).__name__}: {exc}"
        s, b = session.stream, session.book
        stream = {
            "seconds": self.seconds,
            "started_ms": started,
            "connections": s.connections,
            "messages": s.messages,
            "invalid_messages": s.invalid_messages,
            "connected_at_check": at_check["connected"],
            "last_message_local_ms": s.last_message_local_ms,
            "book_events_applied": b.events_applied,
            "book_gaps_detected": b.gaps_detected,
            "book_corruptions_detected": b.corruptions_detected,
            "book_syncs": b.syncs,
        }
        return Observation(verdict=verdict, stream=stream, error=error)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def freeze(
    cfg: AppConfig, ledger: Ledger, repo: Path, *, now_ms: int | None = None
) -> dict[str, Any]:
    """Write ``freeze.json`` once. Refuses if it exists or the source tree is dirty."""
    if ledger.freeze_path.exists():
        raise FileExistsError(f"{ledger.freeze_path} exists: the experiment is already frozen")
    dirty = _git("status", "--porcelain", "--", "src", "config", cwd=repo)
    if dirty:
        raise RuntimeError(f"uncommitted changes under src/ or config/:\n{dirty}")
    now = utc_now_ms() if now_ms is None else now_ms
    fstart = floor_to_timeframe(now, H4) + H4.ms
    record = {
        "strategy": STRATEGY_NAME,
        "strategy_version": STRATEGY_VERSION,
        "frozen_at_ms": now,
        "git_commit": _git("rev-parse", "HEAD", cwd=repo),
        "forward_start_ms": fstart,
        "warmup_start_ms": fstart - WARMUP_BARS_4H * H4.ms,
        "initial_equity_quote": initial_equity(cfg),
        "risk_checks_not_applicable": list(NOT_APPLICABLE_WITHOUT_STOP),
        **fingerprint(cfg),
        "experiment_config": experiment_config(cfg),
    }
    ledger.write_json_atomic("freeze.json", record)
    return record
