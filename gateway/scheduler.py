"""Queue answers by priority, fairly between teams, and run them one at a time.

The pipeline decodes one answer at a time today (pipeline micro-batching is
on the roadmap), so the queue is where teams share the office: interactive
teams (priority 0) go before batch teams, and inside a priority level teams
take turns, so one team's burst cannot starve the others.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from typing import Callable

from .sessions import Session, Status

log = logging.getLogger(__name__)


class QueueFull(Exception):
    pass


class FairQueue:
    """Priority levels; round-robin between teams inside a level. Thread-safe."""

    def __init__(self, capacity: int = 64):
        self.capacity = capacity
        self._levels: dict[int, "OrderedDict[str, deque[Session]]"] = {}
        self._size = 0
        self._cond = threading.Condition()
        self._closed = False

    def __len__(self) -> int:
        with self._cond:
            return self._size

    def put(self, session: Session) -> int:
        """Enqueue; returns how many sessions are ahead of it."""
        with self._cond:
            if self._closed:
                raise QueueFull("El gateway se está cerrando")
            if self._size >= self.capacity:
                raise QueueFull("La cola está llena")
            teams = self._levels.setdefault(session.priority, OrderedDict())
            teams.setdefault(session.team, deque()).append(session)
            self._size += 1
            self._cond.notify()
            return self._size - 1

    def get(self, timeout: float | None = None) -> Session | None:
        with self._cond:
            if not self._cond.wait_for(lambda: self._size or self._closed, timeout):
                return None
            if not self._size:
                return None
            level = min(p for p, teams in self._levels.items() if teams)
            teams = self._levels[level]
            team, sessions = next(iter(teams.items()))
            session = sessions.popleft()
            # The team goes to the back of its level, so the next team gets a turn.
            del teams[team]
            if sessions:
                teams[team] = sessions
            self._size -= 1
            return session

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed


class Scheduler:
    """One worker thread that takes the next session and runs it."""

    def __init__(self, run: Callable[[Session], None], queue: FairQueue | None = None,
                 *, on_done: Callable[[Session], None] | None = None,
                 on_idle: Callable[[], None] | None = None, idle_s: float = 2.0):
        self.queue = queue or FairQueue()
        self._run = run
        self._on_done = on_done
        self._on_idle = on_idle  # runs on this thread, so it never races an answer
        self._idle_s = idle_s
        self.current: Session | None = None
        self._thread = threading.Thread(target=self._loop, name="scheduler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self.queue.close()
        self._thread.join(timeout)

    def submit(self, session: Session) -> int:
        return self.queue.put(session)

    def _loop(self) -> None:
        while True:
            session = self.queue.get(timeout=self._idle_s if self._on_idle else None)
            if session is None:
                if self.queue.closed:
                    return
                try:
                    self._on_idle()
                except Exception:  # noqa: BLE001
                    log.exception("idle maintenance failed")
                continue
            if session.cancelled.is_set():
                session.finish(Status.CANCELLED, error="cancelled while queued")
            else:
                self.current = session
                try:
                    self._run(session)
                finally:
                    self.current = None
            if self._on_done:
                try:
                    self._on_done(session)
                except Exception:  # noqa: BLE001
                    log.exception("on_done failed for %s", session.id)
