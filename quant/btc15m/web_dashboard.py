"""Local web dashboard for the bot (no extra dependencies).

A tiny asyncio HTTP server that serves one self-contained page
(``dashboard.html``) plus three JSON endpoints:

    GET /api/state    current state (live engine, or the latest logs offline)
    GET /api/stream   Server-Sent Events: the full state once a second, plus a
                      light ``event: tick`` (latest price / book) every 200 ms
    GET /api/report   the research report (artifacts/report.json)

Two ways to run it:

* inside the live engine (default ``--web-port 8765``): state comes straight
  from ``LiveEngine.public_state``;
* stand-alone over saved logs, when the bot is not running::

      python -m btc15m.web_dashboard --live-dir live_out --report artifacts/report.json

It binds to 127.0.0.1 by default: the page is for you, not the internet.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import math
import os
import time
from typing import Callable, Optional
from urllib.parse import urlsplit

from .core import NS_PER_S, window_end_ns

HTML_PATH = os.path.join(os.path.dirname(__file__), "dashboard.html")


def clean(o):
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            o = o.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


class DashboardServer:
    def __init__(self, provider: Callable[[], dict], host: str = "127.0.0.1", port: int = 8765,
                 report_path: Optional[str] = None, push_every_s: float = 1.0,
                 tick_provider: Optional[Callable[[], dict]] = None, tick_every_s: float = 0.2) -> None:
        self.provider = provider
        self.tick_provider = tick_provider
        self.tick_every_s = tick_every_s
        self.host, self.port = host, port
        self.report_path = report_path
        self.push_every_s = push_every_s
        self.server: Optional[asyncio.base_events.Server] = None
        self.clients = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, self.host, self.port)
        self.port = self.server.sockets[0].getsockname()[1]  # resolves port 0 to the real one
        print(f"web dashboard: http://{self.host}:{self.port}/", flush=True)

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            try:
                await asyncio.wait_for(self.server.wait_closed(), timeout=1.0)
            except asyncio.TimeoutError:
                pass

    def _state_json(self) -> bytes:
        try:
            return json.dumps(clean(self.provider()), separators=(",", ":")).encode()
        except Exception as e:  # noqa: BLE001 - never kill the page over one bad state
            return json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()

    def _report_json(self) -> bytes:
        p = self.report_path
        if not p or not os.path.exists(p):
            return json.dumps({"missing": True, "path": p}).encode()
        with open(p) as f:
            return json.dumps(clean(json.load(f))).encode()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=5)
            while True:  # drain headers
                h = await asyncio.wait_for(reader.readline(), timeout=5)
                if h in (b"\r\n", b"\n", b""):
                    break
            parts = line.decode(errors="replace").split()
            if len(parts) < 2 or parts[0] != "GET":
                return await self._send(writer, 405, b"method not allowed", "text/plain")
            path = urlsplit(parts[1]).path
            if path in ("/", "/index.html"):
                with open(HTML_PATH, "rb") as f:
                    return await self._send(writer, 200, f.read(), "text/html; charset=utf-8")
            if path == "/api/state":
                return await self._send(writer, 200, self._state_json(), "application/json")
            if path == "/api/report":
                return await self._send(writer, 200, self._report_json(), "application/json")
            if path == "/api/stream":
                return await self._stream(writer)
            return await self._send(writer, 404, b"not found", "text/plain")
        except (asyncio.TimeoutError, ConnectionError, OSError):
            pass
        finally:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass

    async def _send(self, writer: asyncio.StreamWriter, code: int, body: bytes, ctype: str) -> None:
        reason = {200: "OK", 404: "Not Found", 405: "Method Not Allowed"}.get(code, "OK")
        head = (f"HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                "Cache-Control: no-store\r\nConnection: close\r\n\r\n")
        writer.write(head.encode() + body)
        await writer.drain()

    async def _stream(self, writer: asyncio.StreamWriter) -> None:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: keep-alive\r\n\r\n")
        self.clients += 1
        try:
            last_full = -1e9
            while True:
                t = time.monotonic()
                if t - last_full >= self.push_every_s:
                    writer.write(b"data: " + self._state_json() + b"\n\n")
                    last_full = t
                elif self.tick_provider is not None:
                    try:
                        tick = json.dumps(clean(self.tick_provider()), separators=(",", ":")).encode()
                        writer.write(b"event: tick\ndata: " + tick + b"\n\n")
                    except Exception:  # noqa: BLE001
                        pass
                await writer.drain()
                await asyncio.sleep(self.tick_every_s if self.tick_provider is not None else self.push_every_s)
        finally:
            self.clients -= 1


# --------------------------------------------------------------------------
# Offline provider: the latest saved logs, when the bot is not running
# --------------------------------------------------------------------------


def _tail_lines(path: str, max_bytes: int = 8_000_000) -> list:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
            f.readline()  # drop partial line
        return [ln for ln in f.read().decode(errors="replace").splitlines() if ln.strip()]


class LogProvider:
    """Builds the same state shape as LiveEngine.public_state from recorder files."""

    def __init__(self, live_dir: str) -> None:
        self.dir = live_dir
        self._cache_key = None
        self._cache: dict = {}

    def __call__(self) -> dict:
        files = sorted(glob.glob(os.path.join(self.dir, "scored", "scored-*.jsonl")))
        sfile = os.path.join(self.dir, "settlements.jsonl")
        key = tuple((p, os.path.getmtime(p)) for p in files[-1:]) + ((os.path.getmtime(sfile),) if os.path.exists(sfile) else ())
        if key == self._cache_key:
            return self._cache
        rows = []
        for p in files[-2:]:
            for ln in _tail_lines(p):
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
        settled = []
        if os.path.exists(sfile):
            for ln in _tail_lines(sfile, 2_000_000)[-20:]:
                try:
                    settled.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
        info = {}
        try:
            with open(os.path.join(self.dir, "run_info.json")) as f:
                info = json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
        src = info.get("source") or {"kind": "unknown", "label": "unknown source"}
        disp = "SIMULATOR" if src.get("kind") == "sim" else ("LIVE: " + src["label"] if src.get("kind") == "live" else "unknown source")
        state = {"mode": "offline", "now": time.time_ns(), "speed": 1.0, "quote_source": "logs", "initial_bankroll": None,
                 "source": dict(src, display=disp), "model_feed_mismatch": bool(info.get("model_feed_mismatch")),
                 "current": {}, "history": [], "health": {"venues": []}, "live_scores": {"n": 0}, "settled": settled[::-1],
                 "log_dir": os.path.abspath(self.dir)}
        if rows:
            last = rows[-1]
            cut = last["ts"] - 3600 * NS_PER_S
            state["history"] = [{
                "ts": r["ts"], "window_id": r.get("window_id"), "p_base": r.get("p_base"), "p_cal": r.get("p_cal"),
                "p_linear": r.get("p_linear"),
                "p_mkt": (0.5 * (r["mkt_bid"] + r["mkt_ask"]) if r.get("mkt_bid") is not None and r.get("mkt_ask") is not None else None),
                "S": r.get("S"), "K": r.get("K"), "bankroll": r.get("bankroll"), "safe_mode": r.get("safe_mode"), "action": r.get("action"),
                "warm": int((r.get("is_warmed_up") or 0) >= 1),
            } for r in rows if r["ts"] >= cut]
            cur = dict(last)
            cur["window_end"] = window_end_ns(int(last["window_id"]))
            cur["safe_reasons"] = [x for x in str(last.get("safe_reasons") or "").split(",") if x]
            state["current"] = cur
            state["now"] = last["ts"]
            state["health"] = {"venues": [], "infer_p50": None, "infer_p99": None, "queue": last.get("queue_depth"),
                               "dropped": last.get("dropped"), "scored": len(rows)}
            n = 0
            acc = {"brier_base": 0.0, "brier_cal": 0.0}
            for s in settled:
                if s.get("brier_cal") is not None:
                    n += 1
                    acc["brier_base"] += s["brier_base"]
                    acc["brier_cal"] += s["brier_cal"]
            state["live_scores"] = dict(acc, n=n)
        self._cache_key, self._cache = key, state
        return state


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Web dashboard over saved bot logs (when the bot is not running)")
    ap.add_argument("--live-dir", default="live_out")
    ap.add_argument("--report", default="artifacts/report.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)

    async def run():
        srv = DashboardServer(LogProvider(a.live_dir), a.host, a.port, a.report)
        await srv.start()
        await asyncio.Event().wait()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
