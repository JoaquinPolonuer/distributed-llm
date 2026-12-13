"""Append-only, hash-chained audit log.

Each JSONL line carries `prev` (the hash of the previous line) and `hash`
(SHA-256 of its own canonical JSON without `hash`). Editing or deleting a
line breaks every later hash, which `verify` reports. This proves tampering
happened; it does not stop someone with write access from rewriting the
whole file, so ship it to another machine for that (roadmap).

Records hold metadata only: who, which team, model, token counts, which
Macs served, failovers, admin actions. Prompt and answer text are never written.

Several processes may append (the gateway and the `people` command line):
each record takes an exclusive file lock and chains to the line on disk.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
from pathlib import Path

GENESIS = "0" * 64


def _hash(record: dict) -> str:
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


class AuditLog:
    def __init__(self, path: Path, *, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600))
        self._clock = clock
        self._lock = threading.Lock()
        self._tail_hash()  # refuse to start on a damaged log

    def _tail_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with self.path.open(encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    last = json.loads(line)["hash"]
                except (ValueError, KeyError, TypeError):
                    raise RuntimeError(
                        f"{self.path}:{number} está dañado; revisalo con "
                        "`python -m gateway audit` antes de seguir") from None
        return last

    def record(self, action: str, **fields) -> dict:
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes
            entry = dict(t=round(self._clock(), 6), action=action, prev=_last_hash(self.path),
                         **fields)
            entry["hash"] = _hash(entry)
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return entry


def _last_hash(path: Path, chunk: int = 1 << 16) -> str:
    """The hash on the last line, reading only the end of the file."""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        end = f.tell()
        data = b""
        while end > 0:
            start = max(0, end - chunk)
            f.seek(start)
            data = f.read(end - start) + data
            end = start
            lines = [line for line in data.splitlines() if line.strip()]
            if len(lines) > 1 or (lines and start == 0):
                return json.loads(lines[-1])["hash"]
    return GENESIS


def verify(path: Path) -> tuple[bool, int, str]:
    """(intact, lines checked, problem). Problem is "" when intact."""
    ok, count, problem, _, _ = _verify_from(Path(path), 0, GENESIS, 0)
    return ok, count, problem


def _verify_from(path: Path, offset: int, previous: str, count: int):
    """Check lines from byte `offset`, chaining from `previous`.

    -> (intact, records, problem, offset after the last whole line, its hash).
    Reads under a shared lock, so a line being appended is never half-read.
    """
    with path.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        f.seek(offset)
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # not ours to judge until its writer finishes it
            offset += len(raw)
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
                claimed = entry.pop("hash")
            except (json.JSONDecodeError, KeyError, AttributeError):
                return False, count, f"línea {count + 1}: formato inválido", offset, previous
            if entry.get("prev") != previous:
                return False, count, f"línea {count + 1}: la cadena se corta", offset, previous
            if _hash(entry) != claimed:
                return False, count, f"línea {count + 1}: contenido modificado", offset, previous
            previous = claimed
            count += 1
    return True, count, "", offset, previous


class AuditCheck:
    """Keeps verifying a growing log cheaply: new lines on every call, and the
    whole file again every `full_every_s` (an edit in place keeps the size).

    A file that shrank, or a problem already found, makes it start over.
    """

    def __init__(self, path: Path, *, full_every_s: float = 60.0, clock=time.monotonic):
        self.path = Path(path)
        self._full_every_s = full_every_s
        self._clock = clock
        self._lock = threading.Lock()
        self._offset, self._previous, self._count = 0, GENESIS, 0
        self._problem = ""
        self._last_full = clock()

    def status(self) -> dict:
        with self._lock:
            try:
                size = self.path.stat().st_size
            except OSError:
                return dict(intact=False, records=0, problem="no se encuentra el registro")
            now = self._clock()
            if size < self._offset or self._problem or now - self._last_full >= self._full_every_s:
                self._offset, self._previous, self._count, self._problem = 0, GENESIS, 0, ""
                self._last_full = now
            ok, count, problem, offset, previous = _verify_from(
                self.path, self._offset, self._previous, self._count)
            if ok:
                self._offset, self._previous, self._count = offset, previous, count
            else:
                self._problem = problem
            return dict(intact=ok, records=count, problem=problem)
