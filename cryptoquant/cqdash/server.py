"""Read-only local HTTP server (standard library only).

* GET only; every other method is answered 405. There is no endpoint that writes.
* Binds to 127.0.0.1 by default and checks the Host header (DNS-rebinding guard).
* Static files are served from a fixed allow-list built at start-up; no path from the
  request ever reaches the filesystem.
* ``source`` query values are validated against the configured source ids.
* Strict Content-Security-Policy: scripts, styles and data from this origin only.
* One bundle per (source, snapshot signature) is cached; a new ledger commit or file
  change produces a new signature and a fresh bundle.
"""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from cqdash.bundle import build_bundle
from cqdash.sources import SourceError, SourceRegistry, default_sources, parse_source, repo_root

log = logging.getLogger("cqdash")
STATIC = Path(__file__).resolve().parent / "static"
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


class Dashboard:
    """Sources + configuration + bundle cache. Shared by all request threads."""

    def __init__(self, registry: SourceRegistry, cfg: Any, fingerprint: str | None) -> None:
        self.registry = registry
        self.cfg = cfg
        self.fingerprint = fingerprint
        self._cache: dict[str, tuple[str, bytes]] = {}
        self._lock = threading.Lock()

    def sources(self) -> list[dict[str, Any]]:
        out = []
        for sid in self.registry.ids():
            spec = self.registry.spec(sid)
            try:
                sig: str | None = self.registry.signature(sid)
                err = None
            except SourceError as exc:
                sig, err = None, str(exc)
            out.append(
                {
                    "id": sid,
                    "label": spec.label,
                    "kind": spec.kind,
                    "target": spec.target,
                    "expect": spec.expect,
                    "available": sig is not None,
                    "signature": sig,
                    "error": err,
                }
            )
        return out

    def meta(self, sid: str) -> dict[str, Any]:
        try:
            return {"id": sid, "signature": self.registry.signature(sid), "error": None}
        except SourceError as exc:
            return {"id": sid, "signature": None, "error": str(exc)}

    def bundle(self, sid: str) -> bytes:
        with self._lock:
            snap = self.registry.snapshot(sid)
            hit = self._cache.get(sid)
            if hit is not None and hit[0] == snap.signature and snap.available:
                return hit[1]
            doc = build_bundle(snap, self.cfg, int(time.time() * 1000), self.fingerprint)
            body = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
            if snap.available:
                self._cache[sid] = (snap.signature, body)
            return body


def make_handler(app: Dashboard, allowed_hosts: set[str]) -> type[BaseHTTPRequestHandler]:
    files = {f"/static/{p.name}": p for p in STATIC.iterdir() if p.is_file()}
    files["/"] = STATIC / "index.html"

    class Handler(BaseHTTPRequestHandler):
        server_version = "cqdash"
        sys_version = ""

        def log_message(self, fmt: str, *args: Any) -> None:
            log.info("%s %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj, allow_nan=False).encode(), "application/json")

        def _refuse(self) -> None:
            self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
            self.send_header("Allow", "GET, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _refuse  # noqa: N815

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
            if host not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "host not allowed"})
                return
            url = urlsplit(self.path)
            if len(self.path) > 2048:
                self._json(HTTPStatus.REQUEST_URI_TOO_LONG, {"error": "request too long"})
                return
            if url.path in files:
                p = files[url.path]
                ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype.endswith("javascript"):
                    ctype += "; charset=utf-8"
                self._send(HTTPStatus.OK, p.read_bytes(), ctype)
                return
            q = parse_qs(url.query, max_num_fields=4)
            try:
                if url.path == "/api/v1/sources":
                    self._json(HTTPStatus.OK, {"sources": app.sources()})
                    return
                if url.path in ("/api/v1/bundle", "/api/v1/meta"):
                    vals = q.get("source", [])
                    if len(vals) != 1 or vals[0] not in app.registry.ids():
                        self._json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "unknown or missing source", "sources": app.registry.ids()},
                        )
                        return
                    if url.path.endswith("meta"):
                        self._json(HTTPStatus.OK, app.meta(vals[0]))
                    else:
                        self._send(HTTPStatus.OK, app.bundle(vals[0]), "application/json")
                    return
            except Exception:  # never leak a traceback to the client
                log.exception("request failed: %s", url.path)
                self._json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error (see server log)"}
                )
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def _fetch_loop(repo: Path, refs: list[str], every: float, stop: threading.Event) -> None:
    """Optional: keep remote-tracking refs current. Writes only git's own refs, never the
    ledger files; read-only for the experiment."""
    remote_branches = sorted({r.split("/", 1)[1] for r in refs if r.startswith("origin/")})
    while not stop.wait(every):
        out = subprocess.run(
            ["git", "-C", str(repo), "fetch", "--quiet", "origin", *remote_branches],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if out.returncode != 0:
            log.warning("git fetch failed: %s", out.stderr.strip()[-200:])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m cqdash", description="Read-only CryptoQuant dashboard"
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--source",
        action="append",
        default=[],
        help="id=git:REF[@production|test|snapshot] or id=dir:PATH[@...]; repeatable. "
        "Default: production=origin/forward-ledger, test=origin/forward-ledger-test, "
        "snapshot=cryptoquant/forward_ledger",
    )
    ap.add_argument(
        "--fetch-every",
        type=float,
        default=0.0,
        help="seconds between `git fetch` of the git sources (0 = never; default)",
    )
    ap.add_argument("--allow-host", action="append", default=[], help="extra accepted Host header")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 1 <= args.port <= 65535:
        ap.error("invalid port")
    if args.host not in LOOPBACK and args.host != "0.0.0.0":
        log.warning("binding to %s: the dashboard is read-only but exposes the ledger", args.host)

    from cryptoquant.config import load_config  # noqa: PLC0415
    from cryptoquant.forward.frozen import fingerprint  # noqa: PLC0415

    # Only the execution-mode flags are passed; no exchange credential is ever loaded.
    cfg = load_config(env={"PAPER_TRADING": "true", "LIVE_TRADING_ENABLED": "false"})
    fp = fingerprint(cfg)["fingerprint"]
    repo = repo_root(Path(__file__).resolve().parent)
    try:
        specs = [parse_source(s) for s in args.source] or default_sources(repo)
        registry = SourceRegistry(repo, specs)
    except SourceError as exc:
        ap.error(str(exc))
    app = Dashboard(registry, cfg, fp)
    hosts = LOOPBACK | {h.lower() for h in args.allow_host}
    if args.host not in ("0.0.0.0",):
        hosts.add(args.host.lower())
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app, hosts))
    stop = threading.Event()
    if args.fetch_every > 0:
        refs = [s.target for s in specs if s.kind == "git"]
        threading.Thread(
            target=_fetch_loop, args=(repo, refs, max(args.fetch_every, 60.0), stop), daemon=True
        ).start()
    print(
        f"CryptoQuant dashboard (read-only) on http://{args.host}:{args.port}/  "
        f"fingerprint {fp[:12]}…  sources: {', '.join(registry.ids())}",
        file=sys.stderr,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()
        registry.close()
    return 0
