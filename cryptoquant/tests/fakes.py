"""Test doubles. Synthetic candles here exist only to exercise logic, never as market data."""

from __future__ import annotations

import hashlib
import io
import zipfile
from typing import Any

import ccxt

from cryptoquant.core.timeutils import Timeframe


def kline_row(open_ms: int, tf: Timeframe, price: float = 100.0, vol: float = 2.0) -> list[Any]:
    return [
        open_ms,
        str(price),
        str(price + 1),
        str(price - 1),
        str(price + 0.5),
        str(vol),
        open_ms + tf.ms - 1,
        str(vol * price),
        10,
        str(vol / 2),
        str(vol * price / 2),
        "0",
    ]


class FakeExchange:
    """Mimics the CCXT raw methods the client uses. ``missing`` open times never exist."""

    def __init__(self, now_ms: int, missing: set[int] | None = None, listing_ms: int = 0) -> None:
        self.now_ms = now_ms
        self.listing_ms = listing_ms
        self.missing = missing or set()
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.last_response_headers: dict[str, str] = {"x-mbx-used-weight-1m": "10"}
        self.last_http_status = 200
        self.fail_next: list[BaseException] = []
        self.apiKey = ""
        self.secret = ""

    def _maybe_fail(self) -> None:
        if self.fail_next:
            raise self.fail_next.pop(0)

    def publicGetKlines(self, p: dict[str, Any]) -> list[list[Any]]:  # noqa: N802
        self.calls.append(("klines", p))
        self._maybe_fail()
        tf = Timeframe(p["interval"])
        start = p.get("startTime", self.now_ms - 500 * tf.ms)
        start = max(start, self.listing_ms)
        if start % tf.ms:
            start += tf.ms - start % tf.ms  # first aligned open time >= startTime
        end = min(p.get("endTime", self.now_ms), self.now_ms)
        out = []
        t = start
        while t <= end and len(out) < p.get("limit", 500):
            if t not in self.missing:
                out.append(kline_row(t, tf, 100 + (t // tf.ms) % 7))
            t += tf.ms
        return out

    def publicGetTime(self) -> dict[str, int]:  # noqa: N802
        return {"serverTime": self.now_ms}


def make_zip(name: str, rows: list[list[Any]]) -> tuple[bytes, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name.replace(".zip", ".csv"), "\n".join(",".join(map(str, r)) for r in rows))
    blob = buf.getvalue()
    return blob, f"{hashlib.sha256(blob).hexdigest()}  {name}\n"


class FakeResponse:
    def __init__(self, status: int, content: bytes = b"") -> None:
        self.status_code = status
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeHttp:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.requested: list[str] = []

    def get(self, url: str, timeout: float) -> FakeResponse:
        self.requested.append(url)
        for suffix, blob in self.files.items():
            if url.endswith(suffix):
                return FakeResponse(200, blob)
        return FakeResponse(404)


RATE_LIMITED = ccxt.DDoSProtection("429")
