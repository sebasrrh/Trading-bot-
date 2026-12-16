import asyncio
import json
import math

from btc15m.web_dashboard import DashboardServer, clean


def test_clean_replaces_nan():
    assert clean({"a": math.nan, "b": [1.0, math.inf], "c": "x"}) == {"a": None, "b": [1.0, None], "c": "x"}


async def _get(port, path, n=65536):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    await w.drain()
    data = await asyncio.wait_for(r.read(n) if path != "/api/stream" else r.readuntil(b"\n\n"), timeout=5)
    w.close()
    head, _, body = data.partition(b"\r\n\r\n")
    return head.decode(), body


def test_server_endpoints(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"overall": {"p_base": {"log_loss": 0.44}}}))

    async def main():
        srv = DashboardServer(lambda: {"mode": "live", "x": math.nan}, port=0, report_path=str(report))
        await srv.start()
        try:
            h, b = await _get(srv.port, "/")
            assert "200 OK" in h and b"<html" in b
            h, b = await _get(srv.port, "/api/state")
            assert json.loads(b) == {"mode": "live", "x": None}
            h, b = await _get(srv.port, "/api/report")
            assert json.loads(b)["overall"]["p_base"]["log_loss"] == 0.44
            h, b = await _get(srv.port, "/api/stream")
            assert "text/event-stream" in h and json.loads(b[len(b"data: "):])["mode"] == "live"
            h, _ = await _get(srv.port, "/nope")
            assert "404" in h
        finally:
            await srv.close()

    asyncio.run(main())


def test_missing_report():
    srv = DashboardServer(dict, report_path="/nonexistent/report.json")
    assert json.loads(srv._report_json())["missing"] is True
