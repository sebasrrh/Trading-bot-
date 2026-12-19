"""Experimental quantum research dashboard (read-only, separate process).

It is deliberately not part of the production dashboard (port 8765): it runs
on its own port, reads only files under the research output folder, and has
no endpoint that writes anything or talks to an exchange.

    python -m btc15m.quantum.dashboard --out artifacts_quantum      # http://127.0.0.1:8766/

Endpoints (GET only):
    /               the page (quantum_dashboard.html)
    /api/quantum    report + sensitivity + frozen manifest + paper ledger summary
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

HTML_PATH = os.path.join(os.path.dirname(__file__), "quantum_dashboard.html")


def _clean(o):
    import math

    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _load(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def state(out: str, recent: int = 30) -> dict:
    from .paper import summary

    led_path = os.path.join(out, "paper_ledger.jsonl")
    tail = []
    if os.path.exists(led_path):
        with open(led_path) as f:
            lines = [x for x in f if x.strip()]
        for x in lines[-recent:]:
            r = json.loads(x)
            r.pop("features", None)
            tail.append(r)
    rep = _load(os.path.join(out, "quantum_report.json"))
    if isinstance(rep, dict):
        rep.pop("config", None)
    return _clean({"out": os.path.abspath(out), "report": rep,
                   "sensitivity": _load(os.path.join(out, "sensitivity.json")),
                   "manifest": _load(os.path.join(out, "frozen", "manifest.json")),
                   "ledger": summary(out), "recent": tail[::-1]})


def make_handler(out: str):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                with open(HTML_PATH, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/api/quantum":
                try:
                    body = json.dumps(state(out), separators=(",", ":"), default=str).encode()
                except Exception as e:  # noqa: BLE001
                    body = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()
                return self._send(200, body, "application/json")
            return self._send(404, b"not found", "text/plain")

        def log_message(self, *args):  # quiet
            pass

    return H


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="artifacts_quantum")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(a.out))
    print(f"quantum research dashboard (experimental, read-only): http://{a.host}:{srv.server_address[1]}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
