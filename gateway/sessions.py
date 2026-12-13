"""One session per answer. The session, not the engine, owns the answer.

The only state that must survive a Mac leaving is the list of committed
token ids: every KV cache can be rebuilt from `prompt + committed`. So the
runner appends to `committed` after every verification, and a failover
simply resumes from there on a new engine.

Consumers (the HTTP handler) read `Update`s from a queue they get from
`session.attach()`, so the engine thread never blocks on a slow client.
Every attached queue receives every update (two retries with the same
Idempotency-Key both see the answer end).
"""
from __future__ import annotations

import enum
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable


class Status(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    RECOVERING = "recovering"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINAL = (Status.DONE, Status.FAILED, Status.CANCELLED)


@dataclass(frozen=True)
class Update:
    kind: str  # "text", "status", "done", "error"
    text: str = ""
    detail: dict = field(default_factory=dict)


class TextAssembler:
    """Turns committed ids into text pieces, holding back split UTF-8 characters."""

    def __init__(self, decode: Callable[[list[int]], str]):
        self._decode = decode
        self._ids: list[int] = []
        self._text = ""

    def add(self, ids: list[int]) -> str:
        self._ids.extend(ids)
        text = self._decode(self._ids)
        if text.endswith("�"):
            return ""  # incomplete character: the next token completes it
        piece, self._text = text[len(self._text):], text
        return piece

    @property
    def text(self) -> str:
        return self._text


@dataclass
class Failover:
    at_token: int
    lost: tuple[str, ...]
    plan: str
    model: str
    gap_s: float


@dataclass(eq=False)
class Session:
    team: str
    priority: int
    model: str
    prompt_ids: list[int]
    max_tokens: int
    eos_ids: frozenset[int]
    assembler: TextAssembler
    preview: str = ""  # first words of the prompt, for the console only
    allowed: tuple[str, ...] = ()  # models this answer may run on, best first (empty: any)
    person: str | None = None  # the person's id; None for a team (service) key
    id: str = field(default_factory=lambda: "chatcmpl-" + uuid.uuid4().hex[:24])
    created: float = field(default_factory=time.time)
    queued: float = field(default_factory=time.monotonic)  # monotonic, when it entered
    started: float | None = None  # monotonic, when the runner took it from the queue
    ended: float | None = None  # monotonic, when it reached a final status
    committed: list[int] = field(default_factory=list)
    status: Status = Status.QUEUED
    finish_reason: str | None = None
    error: str | None = None
    served_by: set = field(default_factory=set)
    models_used: list[tuple[str, int]] = field(default_factory=list)  # (model, first token index)
    failovers: list[Failover] = field(default_factory=list)
    _subscribers: list = field(default_factory=list, repr=False)
    cancelled: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def attach(self) -> "queue.Queue[Update]":
        """A fresh update queue for a (re)connecting client.

        It starts with the text committed so far, so a client that retries
        with the same Idempotency-Key gets the whole answer exactly once.
        Call `detach` when the client is gone.
        """
        with self._lock:
            fresh: "queue.Queue[Update]" = queue.Queue()
            if self.text:
                fresh.put(Update("text", self.text))
            if self.status in FINAL:
                fresh.put(self._final_update())
            else:
                self._subscribers.append(fresh)
            return fresh

    def detach(self, updates: "queue.Queue[Update]") -> None:
        with self._lock:
            if updates in self._subscribers:
                self._subscribers.remove(updates)

    def _publish(self, update: Update) -> None:
        with self._lock:
            self._put(update)

    def _put(self, update: Update) -> None:
        """Deliver to every attached client. Caller holds `_lock`."""
        for subscriber in self._subscribers:
            subscriber.put(update)

    def _final_update(self) -> Update:
        if self.status is Status.DONE:
            return Update("done", detail=dict(finish_reason=self.finish_reason))
        return Update("error", self.error or self.status.value)

    @property
    def remaining(self) -> int:
        return self.max_tokens - len(self.committed)

    @property
    def complete(self) -> bool:
        return (len(self.committed) >= self.max_tokens
                or bool(self.committed and self.committed[-1] in self.eos_ids))

    def commit(self, ids: list[int]) -> None:
        """Append verified tokens (trimmed at EOS and the budget) and publish their text."""
        fresh = []
        for token in ids:
            if self.complete:
                break
            fresh.append(token)
            self.committed.append(token)
        visible = [t for t in fresh if t not in self.eos_ids]
        if visible:
            with self._lock:
                piece = self.assembler.add(visible)
                if piece:
                    self._put(Update("text", piece))

    def set_status(self, status: Status, **detail) -> None:
        self.status = status
        self._publish(Update("status", status.value, detail))

    def finish(self, status: Status, *, reason: str | None = None, error: str | None = None):
        with self._lock:
            self.status = status
            self.finish_reason = reason
            self.error = error
            self.ended = time.monotonic()
            self._put(self._final_update())
            self._subscribers.clear()  # every client got the end; nothing more comes
        self.finished.set()

    @property
    def text(self) -> str:
        return self.assembler.text

    @property
    def wait_s(self) -> float | None:
        """Seconds in the queue: until the runner took it, or until it ended there."""
        left = self.started if self.started is not None else self.ended
        return None if left is None else max(0.0, left - self.queued)

    @property
    def generation_s(self) -> float | None:
        """Seconds from leaving the queue to the end (prompt, failovers and tokens)."""
        if self.started is None or self.ended is None:
            return None
        return max(0.0, self.ended - self.started)

    @property
    def served_model(self) -> str:
        """The model that produced the last tokens (the request's name before any)."""
        return self.models_used[-1][0] if self.models_used else self.model


class SessionStore:
    """Recent sessions by id, plus (team, Idempotency-Key) -> session."""

    def __init__(self, keep: int = 500):
        self._keep = keep
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self._idempotent: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def add(self, session: Session, idempotency_key: str | None = None, *,
            owner: str | None = None) -> tuple[Session, bool]:
        """Store `session` -> (session, True), or (the earlier session with that key, False).

        `owner` scopes the Idempotency-Key (default: the session's team).
        """
        owner = owner or session.team
        with self._lock:
            if idempotency_key:
                earlier = self._idempotent.get((owner, idempotency_key))
                if earlier in self._sessions:
                    return self._sessions[earlier], False
                self._idempotent[(owner, idempotency_key)] = session.id
            self._sessions[session.id] = session
            while len(self._sessions) > self._keep:
                old_id, _ = self._sessions.popitem(last=False)
                self._idempotent = {k: v for k, v in self._idempotent.items() if v != old_id}
            return session, True

    def discard(self, session: Session) -> None:
        """Forget a session that never started (e.g. the queue was full), so a
        retry with the same Idempotency-Key is a fresh request."""
        with self._lock:
            self._sessions.pop(session.id, None)
            self._idempotent = {k: v for k, v in self._idempotent.items() if v != session.id}

    def get_idempotent(self, owner: str, key: str) -> Session | None:
        with self._lock:
            session_id = self._idempotent.get((owner, key))
            return self._sessions.get(session_id) if session_id else None

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def active(self) -> list[Session]:
        with self._lock:
            return [s for s in self._sessions.values() if s.status not in FINAL]

    def recent(self, n: int = 20) -> list[Session]:
        with self._lock:
            return list(self._sessions.values())[-n:]
