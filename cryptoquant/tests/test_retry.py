from __future__ import annotations

import random

import ccxt
import pytest

from cryptoquant.data.retry import (
    ExchangeBannedError,
    RetriesExhaustedError,
    RetryPolicy,
    call_with_retry,
)

POLICY = RetryPolicy(max_retries=3, base_seconds=1, max_seconds=8)


def flaky(failures: list[BaseException]):  # type: ignore[no-untyped-def]
    calls = {"n": 0}

    def fn() -> str:
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return "ok"

    return fn, calls


def test_retries_transient_then_succeeds() -> None:
    sleeps: list[float] = []
    fn, calls = flaky([ccxt.RequestTimeout("t"), ccxt.ExchangeNotAvailable("x")])
    assert (
        call_with_retry(fn, policy=POLICY, what="t", sleep=sleeps.append, rng=random.Random(1))
        == "ok"
    )
    assert calls["n"] == 3
    assert len(sleeps) == 2 and all(0 <= s <= 8 for s in sleeps)


def test_non_retryable_fails_fast() -> None:
    fn, calls = flaky([ccxt.BadSymbol("nope")])
    with pytest.raises(ccxt.BadSymbol):
        call_with_retry(fn, policy=POLICY, what="t", sleep=lambda s: None)
    assert calls["n"] == 1


def test_retry_after_is_honoured() -> None:
    sleeps: list[float] = []
    fn, _ = flaky([ccxt.DDoSProtection("429")])
    call_with_retry(
        fn, policy=POLICY, what="t", sleep=sleeps.append, status_and_retry_after=lambda: (429, 30.0)
    )
    assert sleeps == [30.0]


def test_ip_ban_is_not_retried() -> None:
    fn, calls = flaky([ccxt.DDoSProtection("418")])
    with pytest.raises(ExchangeBannedError) as ei:
        call_with_retry(
            fn,
            policy=POLICY,
            what="t",
            sleep=lambda s: None,
            status_and_retry_after=lambda: (418, 600.0),
        )
    assert ei.value.retry_after_s == 600.0
    assert calls["n"] == 1


def test_exhaustion() -> None:
    fn, calls = flaky([ccxt.NetworkError("x")] * 10)
    with pytest.raises(RetriesExhaustedError):
        call_with_retry(fn, policy=POLICY, what="t", sleep=lambda s: None)
    assert calls["n"] == 4


def test_backoff_is_capped_and_grows() -> None:
    rng = random.Random(0)
    caps = [min(8, 2**a) for a in range(6)]
    for a, cap in enumerate(caps):
        assert 0 <= POLICY.backoff(a, rng) <= cap
