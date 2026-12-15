"""Retry with exponential backoff and full jitter, honouring Binance rate-limit rules.

Binance rules (rest-api.md "LIMITS"): HTTP 429 = request-rate limit exceeded; ignoring
429s leads to an IP ban, HTTP 418, lasting 2 minutes to 3 days. Both carry a
``Retry-After`` header in seconds. We always wait at least that long. A 418 is not
retried within the call: it is surfaced so the caller stops all REST traffic.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import ccxt

from cryptoquant.core.errors import CryptoQuantError

log = logging.getLogger(__name__)
T = TypeVar("T")


class ExchangeBannedError(CryptoQuantError):
    """HTTP 418: our IP is banned. All REST traffic must stop until ``retry_after_s``."""

    def __init__(self, retry_after_s: float) -> None:
        super().__init__(f"IP banned by exchange for {retry_after_s:.0f}s (HTTP 418)")
        self.retry_after_s = retry_after_s


class RetriesExhaustedError(CryptoQuantError):
    pass


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_retries: int = 6
    base_seconds: float = 1.0
    max_seconds: float = 60.0

    def backoff(self, attempt: int, rng: random.Random) -> float:
        """Full jitter: uniform(0, min(max, base * 2**attempt))."""
        cap = min(self.max_seconds, self.base_seconds * (2**attempt))
        return rng.uniform(0, cap)


# Errors worth retrying: transport problems and rate limiting. Anything else
# (bad symbol, bad parameters, auth) is a bug or a config error: fail fast.
_RETRYABLE: tuple[type[BaseException], ...] = (
    ccxt.NetworkError,  # includes RequestTimeout, ExchangeNotAvailable, DDoSProtection
    ccxt.RateLimitExceeded,
    ConnectionError,
    TimeoutError,
)


def call_with_retry[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    what: str,
    status_and_retry_after: Callable[[], tuple[int | None, float | None]] = lambda: (None, None),
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Run ``fn`` retrying transient failures.

    ``status_and_retry_after`` reports the HTTP status and Retry-After (seconds) of the
    last response, so rate-limit waits follow the exchange's instruction.
    """
    rng = rng or random.Random()
    last_exc: BaseException | None = None
    for attempt in range(policy.max_retries + 1):
        try:
            return fn()
        except _RETRYABLE as exc:
            last_exc = exc
            status, retry_after = status_and_retry_after()
            if status == 418:
                raise ExchangeBannedError(retry_after or 120.0) from exc
            if attempt == policy.max_retries:
                break
            wait = policy.backoff(attempt, rng)
            if retry_after is not None:
                wait = max(wait, retry_after)
            log.warning(
                "transient error, backing off",
                extra={
                    "what": what,
                    "attempt": attempt + 1,
                    "wait_s": round(wait, 2),
                    "status": status,
                    "error": type(exc).__name__,
                },
            )
            sleep(wait)
    raise RetriesExhaustedError(f"{what}: gave up after {policy.max_retries} retries") from last_exc
