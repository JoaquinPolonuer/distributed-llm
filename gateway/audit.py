"""Append-only, hash-chained audit log.

Each JSONL line carries `prev` (the hash of the previous line) and `hash`
(SHA-256 of its own canonical JSON without `hash`). Editing or deleting a
line breaks every later hash, which `verify` reports. This proves tampering
happened; it does not stop someone with write access from rewriting the
whole file, so ship it to another machine for that (roadmap).

Records hold metadata only: who, which team, model, token counts, which
Macs served, failovers. Prompt and answer text are never written.
"""
from __future__ import annotations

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
        self._last = self._tail_hash()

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
        with self._lock:
            entry = dict(t=round(self._clock(), 6), action=action, prev=self._last, **fields)
            entry["hash"] = _hash(entry)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._last = entry["hash"]
            return entry


def verify(path: Path) -> tuple[bool, int, str]:
    """(intact, lines checked, problem). Problem is "" when intact."""
    previous = GENESIS
    count = 0
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                claimed = entry.pop("hash")
            except (json.JSONDecodeError, KeyError):
                return False, count, f"línea {number}: formato inválido"
            if entry.get("prev") != previous:
                return False, count, f"línea {number}: la cadena se corta"
            if _hash(entry) != claimed:
                return False, count, f"línea {number}: contenido modificado"
            previous = claimed
            count += 1
    return True, count, ""
