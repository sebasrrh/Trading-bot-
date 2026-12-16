"""Asynchronous, compressed capture of raw messages, scored snapshots and
settlement outcomes.

Layout under ``root``::

    raw/YYYYMMDD/HH/{venue}.jsonl.gz     one line per RawMsg: {"r","q","v","s","m"}
    scored/scored-YYYYMMDD.jsonl         every live prediction (features + outputs)
    scored/parquet/YYYYMMDD-NNNNN.parquet  the same rows in columnar chunks
    settlements.jsonl                    finalised windows: K, S_T, y, live scores

The hot path only does ``queue.put_nowait``; a writer task batches every
``flush_s`` and does compression / file I/O in a worker thread. Raw records keep
the exact received text plus arrival time and the global sequence number, so
``iter_raw_records`` + ``live_feed.normalize_raw`` reproduce the live event
stream bit-for-bit for leak-free retraining and audit.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import glob
import gzip
import heapq
import json
import math
import os
from typing import Dict, Iterator, List, Optional

from .core import NS_PER_S


def _utc(ns: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(ns / NS_PER_S, tz=dt.timezone.utc)


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


class Recorder:
    def __init__(self, root: str, flush_s: float = 1.0, parquet_rows: int = 5000, max_queue: int = 2_000_000, enabled: bool = True) -> None:
        self.root = root
        self.flush_s = flush_s
        self.parquet_rows = parquet_rows
        self.enabled = enabled
        self.q: asyncio.Queue = asyncio.Queue(maxsize=max_queue)
        self._raw_fh: Dict[str, gzip.GzipFile] = {}
        self._parquet_buf: List[dict] = []
        self._parquet_day = ""
        self._parquet_n = 0
        self.written = {"raw": 0, "scored": 0, "settlement": 0}
        self.dropped = 0
        os.makedirs(root, exist_ok=True)

    # ---- hot path (non-blocking) ------------------------------------
    def _put(self, kind: str, obj) -> None:
        if not self.enabled:
            return
        try:
            self.q.put_nowait((kind, obj))
        except asyncio.QueueFull:
            self.dropped += 1

    def raw(self, rec) -> None:
        self._put("raw", rec)

    def scored(self, row: dict) -> None:
        self._put("scored", row)

    def settlement(self, row: dict) -> None:
        self._put("settlement", row)

    # ---- writer --------------------------------------------------------
    async def run(self, stop: asyncio.Event) -> None:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.flush_s)
            except asyncio.TimeoutError:
                pass
            batch = []
            while not self.q.empty():
                batch.append(self.q.get_nowait())
            if batch:
                await asyncio.to_thread(self._write, batch)
            if stop.is_set() and self.q.empty():
                break
        await asyncio.to_thread(self._close)

    def _write(self, batch: list) -> None:
        raw_lines: Dict[str, List[bytes]] = {}
        scored: Dict[str, List[str]] = {}
        settles: List[str] = []
        for kind, obj in batch:
            if kind == "raw":
                t = _utc(obj.recv_ns)
                path = os.path.join(self.root, "raw", t.strftime("%Y%m%d"), t.strftime("%H"), f"{obj.venue}.jsonl.gz")
                line = json.dumps({"r": obj.recv_ns, "q": obj.seq, "v": obj.venue, "s": obj.stream, "m": obj.text}, separators=(",", ":"))
                raw_lines.setdefault(path, []).append(line.encode() + b"\n")
            elif kind == "scored":
                row = {k: _clean(v) for k, v in obj.items()}
                day = _utc(int(obj["ts"])).strftime("%Y%m%d")
                scored.setdefault(day, []).append(json.dumps(row, separators=(",", ":")))
                self._parquet(day, row)
            else:
                settles.append(json.dumps({k: _clean(v) for k, v in obj.items()}))
        for path, lines in raw_lines.items():
            fh = self._raw_fh.get(path)
            if fh is None:
                for old in list(self._raw_fh):  # rotate: close other hours' files
                    if os.path.dirname(old) != os.path.dirname(path):
                        self._raw_fh.pop(old).close()
                os.makedirs(os.path.dirname(path), exist_ok=True)
                fh = self._raw_fh[path] = gzip.open(path, "ab", compresslevel=5)
            fh.writelines(lines)
            fh.flush()
            self.written["raw"] += len(lines)
        for day, lines in scored.items():
            p = os.path.join(self.root, "scored", f"scored-{day}.jsonl")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "a") as f:
                f.write("\n".join(lines) + "\n")
            self.written["scored"] += len(lines)
        if settles:
            with open(os.path.join(self.root, "settlements.jsonl"), "a") as f:
                f.write("\n".join(settles) + "\n")
            self.written["settlement"] += len(settles)

    def _parquet(self, day: str, row: dict) -> None:
        if self._parquet_day and day != self._parquet_day:
            self._flush_parquet()
        self._parquet_day = day
        self._parquet_buf.append(row)
        if len(self._parquet_buf) >= self.parquet_rows:
            self._flush_parquet()

    def _flush_parquet(self) -> None:
        if not self._parquet_buf:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        d = os.path.join(self.root, "scored", "parquet")
        os.makedirs(d, exist_ok=True)
        self._parquet_n += 1
        pq.write_table(pa.Table.from_pylist(self._parquet_buf), os.path.join(d, f"{self._parquet_day}-{self._parquet_n:05d}.parquet"), compression="zstd")
        self._parquet_buf = []

    def _close(self) -> None:
        self._flush_parquet()
        for fh in self._raw_fh.values():
            fh.close()
        self._raw_fh.clear()


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------


def _iter_file(path: str) -> Iterator:
    from .live_feed import RawMsg

    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                if not line.endswith("\n"):
                    break  # partially written tail of a live file
                d = json.loads(line)
                yield RawMsg(d["r"], d["v"], d["s"], d["m"], d["q"])
    except (EOFError, gzip.BadGzipFile):
        return


def iter_raw_records(root: str) -> Iterator:
    """All raw records under ``root`` merged in live processing order.

    Every record carries the arrival time and a global sequence number assigned
    at enqueue, and the engine queue is FIFO, so (seq) is the exact order the
    consumer applied them; controls injected by the consumer share the seq of
    the message they preceded and sort first.
    """
    files = sorted(glob.glob(os.path.join(root, "raw", "*", "*", "*.jsonl.gz")))
    its = [_iter_file(p) for p in files]
    key = lambda r: (r.seq, 0 if r.stream == "control" else 1)  # noqa: E731
    return heapq.merge(*its, key=key)


def load_scored(root: str):
    import pandas as pd

    files = sorted(glob.glob(os.path.join(root, "scored", "scored-*.jsonl")))
    if not files:
        return pd.DataFrame()
    rows = []
    for p in files:  # stdlib json: exact float round-trip (pandas read_json is lossy)
        with open(p) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return pd.DataFrame(rows)
