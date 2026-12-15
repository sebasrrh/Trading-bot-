"""Read-only ledger sources.

A source is either a **git ref** (the authoritative ``forward-ledger`` branch, read from
the object database with ``git ls-tree`` / ``git cat-file`` - no checkout, no write) or a
**directory**. Either way the ledger files are copied into a private snapshot directory
under the system temp dir and made read-only, so the analytics never hold a handle on the
authoritative files and a concurrent writer can never be observed half-way.

Only git *read* commands are executed here (``rev-parse``, ``ls-tree``, ``cat-file``,
``log``). The optional periodic ``git fetch`` lives in ``server`` and is off by default.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LEDGER_SUBDIR = "cryptoquant/forward_ledger"
TEST_MARKER = "TEST_LEDGER"
RECORD_SUFFIXES = (".jsonl", ".csv", ".json")
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_FILES = 64
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")


class SourceError(ValueError):
    """A source specification or a source's content is not acceptable."""


@dataclass(frozen=True)
class SourceSpec:
    id: str
    kind: str  # "git" | "dir"
    target: str  # git ref or directory path
    label: str
    expect: str  # "production" | "test" | "snapshot" - what the owner says it should be


@dataclass
class Snapshot:
    spec: SourceSpec
    root: Path | None
    signature: str
    loaded_at_ms: int
    commit: str | None = None
    commit_time_ms: int | None = None
    commit_subject: str | None = None
    files: dict[str, int] = field(default_factory=dict)
    test_marker: bool = False
    error: str | None = None

    @property
    def available(self) -> bool:
        return self.root is not None and self.error is None

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.spec.id,
            "label": self.spec.label,
            "kind": self.spec.kind,
            "target": self.spec.target,
            "expect": self.spec.expect,
            "available": self.available,
            "error": self.error,
            "signature": self.signature,
            "commit": self.commit,
            "commit_time_ms": self.commit_time_ms,
            "commit_subject": self.commit_subject,
            "loaded_at_ms": self.loaded_at_ms,
            "files": dict(sorted(self.files.items())),
            "test_marker": self.test_marker,
        }


def parse_source(text: str) -> SourceSpec:
    """``id=git:REF`` or ``id=dir:PATH`` (optionally ``@expect``: production/test/snapshot)."""
    if "=" not in text or ":" not in text.split("=", 1)[1]:
        raise SourceError(f"source must look like id=git:REF or id=dir:PATH, got {text!r}")
    sid, rest = text.split("=", 1)
    kind, target = rest.split(":", 1)
    expect = "snapshot"
    if "@" in target:
        target, expect = target.rsplit("@", 1)
    sid, kind, target, expect = sid.strip(), kind.strip(), target.strip(), expect.strip()
    if not _ID.match(sid):
        raise SourceError(f"invalid source id {sid!r}")
    if kind not in ("git", "dir"):
        raise SourceError(f"source kind must be git or dir, got {kind!r}")
    if expect not in ("production", "test", "snapshot"):
        raise SourceError(f"expect must be production, test or snapshot, got {expect!r}")
    if kind == "git" and (not _REF.match(target) or ".." in target):
        raise SourceError(f"invalid git ref {target!r}")
    labels = {"production": "Production ledger", "test": "Test ledger", "snapshot": "Snapshot"}
    return SourceSpec(sid, kind, target, f"{labels[expect]} ({target})", expect)


def default_sources(repo: Path) -> list[SourceSpec]:
    return [
        parse_source("production=git:origin/forward-ledger@production"),
        parse_source("test=git:origin/forward-ledger-test@test"),
        parse_source(f"snapshot=dir:{repo / LEDGER_SUBDIR}@snapshot"),
    ]


def repo_root(start: Path) -> Path:
    out = subprocess.run(
        ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise SourceError(f"not inside a git repository: {start}")
    return Path(out.stdout.strip())


def _git(repo: Path, *args: str, binary: bool = False) -> Any:
    # Read-only git plumbing only. GIT_OPTIONAL_LOCKS=0 stops even `git status`-style
    # index refreshes; none of the commands used here write anyway.
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=False, env=env, timeout=60
    )
    if out.returncode != 0:
        msg = out.stderr.decode("utf-8", "replace").strip().splitlines()
        raise SourceError(msg[-1] if msg else f"git {args[0]} failed")
    return out.stdout if binary else out.stdout.decode("utf-8", "replace")


def _allowed(name: str) -> bool:
    return name == TEST_MARKER or (
        "/" not in name and not name.startswith(".") and name.endswith(RECORD_SUFFIXES)
    )


def _make_readonly(root: Path) -> None:
    for p in root.iterdir():
        p.chmod(stat.S_IRUSR | stat.S_IRGRP)
    root.chmod(stat.S_IRUSR | stat.S_IXUSR)


def _remove(root: Path) -> None:
    if not root.exists():
        return
    root.chmod(stat.S_IRWXU)
    for p in root.iterdir():
        p.chmod(stat.S_IRUSR | stat.S_IWUSR)
    shutil.rmtree(root, ignore_errors=True)


class SourceRegistry:
    """The configured sources and their current snapshots (one per source, reused while
    the source's signature is unchanged)."""

    def __init__(self, repo: Path, specs: list[SourceSpec]) -> None:
        ids = [s.id for s in specs]
        if len(ids) != len(set(ids)):
            raise SourceError("duplicate source ids")
        self.repo = repo
        self.specs = {s.id: s for s in specs}
        self._snaps: dict[str, Snapshot] = {}
        self._lock = threading.Lock()

    def ids(self) -> list[str]:
        return list(self.specs)

    def spec(self, sid: str) -> SourceSpec:
        if sid not in self.specs:
            raise SourceError(f"unknown source {sid!r}")
        return self.specs[sid]

    # ------------------------------------------------------------------ signatures
    def signature(self, sid: str) -> str:
        spec = self.spec(sid)
        if spec.kind == "git":
            return (
                "git:"
                + _git(self.repo, "rev-parse", "--verify", "-q", spec.target + "^{commit}").strip()
            )
        root = Path(spec.target)
        if not root.is_dir():
            raise SourceError(f"directory not found: {root}")
        h = hashlib.sha256()
        for p in sorted(root.iterdir()):
            if p.is_file() and _allowed(p.name):
                h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
        return "dir:" + h.hexdigest()

    # ------------------------------------------------------------------ loading
    def snapshot(self, sid: str) -> Snapshot:
        spec = self.spec(sid)
        with self._lock:
            now = int(time.time() * 1000)
            try:
                sig = self.signature(sid)
            except SourceError as exc:
                return Snapshot(spec, None, "", now, error=str(exc))
            cur = self._snaps.get(sid)
            if cur is not None and cur.signature == sig and cur.available:
                return cur
            try:
                snap = self._load(spec, sig, now)
            except SourceError as exc:
                return Snapshot(spec, None, sig, now, error=str(exc))
            if cur is not None and cur.root is not None:
                _remove(cur.root)
            self._snaps[sid] = snap
            return snap

    def _load(self, spec: SourceSpec, sig: str, now: int) -> Snapshot:
        root = Path(tempfile.mkdtemp(prefix=f"cqdash-{spec.id}-"))
        try:
            if spec.kind == "git":
                snap = self._load_git(spec, sig, now, root)
            else:
                snap = self._load_dir(spec, sig, now, root)
        except Exception:
            _remove(root)
            raise
        _make_readonly(root)
        return snap

    def _load_git(self, spec: SourceSpec, sig: str, now: int, root: Path) -> Snapshot:
        commit = sig.split(":", 1)[1]
        listing = _git(self.repo, "ls-tree", "-l", commit, "--", LEDGER_SUBDIR + "/")
        files: dict[str, int] = {}
        for line in listing.splitlines():
            meta, path = line.split("\t", 1)
            _mode, typ, obj, size = meta.split()
            name = path.rsplit("/", 1)[-1]
            if typ != "blob" or not _allowed(name):
                continue  # a stray file in the ledger is ignored here; health reports it
            if int(size) > MAX_FILE_BYTES or len(files) >= MAX_FILES:
                raise SourceError(f"ledger file too large or too many files: {name}")
            data = _git(self.repo, "cat-file", "blob", obj, binary=True)
            (root / name).write_bytes(data)
            files[name] = len(data)
        if not files:
            raise SourceError(f"{spec.target} has no {LEDGER_SUBDIR}/ directory")
        log = _git(self.repo, "log", "-1", "--format=%ct%x09%s", commit).strip()
        ct, _, subject = log.partition("\t")
        return Snapshot(
            spec,
            root,
            sig,
            now,
            commit=commit,
            commit_time_ms=int(ct) * 1000 if ct.isdigit() else None,
            commit_subject=subject[:200],
            files=files,
            test_marker=TEST_MARKER in files,
        )

    def _load_dir(self, spec: SourceSpec, sig: str, now: int, root: Path) -> Snapshot:
        src = Path(spec.target)
        files: dict[str, int] = {}
        for p in sorted(src.iterdir()):
            if not p.is_file() or not _allowed(p.name):
                continue
            if p.stat().st_size > MAX_FILE_BYTES or len(files) >= MAX_FILES:
                raise SourceError(f"ledger file too large or too many files: {p.name}")
            data = p.read_bytes()  # read only; the source file is never opened for writing
            (root / p.name).write_bytes(data)
            files[p.name] = len(data)
        if not files:
            raise SourceError(f"no ledger files in {src}")
        return Snapshot(spec, root, sig, now, files=files, test_marker=TEST_MARKER in files)

    def close(self) -> None:
        with self._lock:
            for s in self._snaps.values():
                if s.root is not None:
                    _remove(s.root)
            self._snaps.clear()
