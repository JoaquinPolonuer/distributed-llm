"""Which Macs are in the pool and whether they can take work.

States, as in exo's membership:

    ALIVE    heartbeats arrive and the owner policy allows work
    DRAINING the owner needs the whole Mac ("none" offer): finish the current
             answer, take nothing new. An owner who is just working ("light")
             keeps the Mac ALIVE as a drafter, but it gives its layers back.
    SUSPECT  heartbeats stopped for `suspect_after_s`; may be a short Wi-Fi blip
    GONE     no heartbeat for `gone_after_s`, or a stage failed during an answer

A node without an agent ("static", declared in the gateway config) never
times out: it is ALIVE until a stage on it fails, then GONE until an operator
revives it. An agent node whose stage failed is GONE for `retry_after_s`,
whatever its heartbeats say. Listeners run after the lock is released. All times come from an injectable
monotonic clock.
"""
from __future__ import annotations

import enum
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Callable


class State(str, enum.Enum):
    ALIVE = "alive"
    DRAINING = "draining"
    SUSPECT = "suspect"
    GONE = "gone"


# What the node agent's owner policy reports (see nodeagent.policy).
OFFERS = ("full", "light", "none")


@dataclass(frozen=True)
class Node:
    id: str
    host: str  # SSH destination, or "local" for a process on the gateway Mac
    label: str
    memory_bytes: int  # what this Mac may lend right now
    state: State = State.ALIVE
    offer: str = "full"
    static: bool = True
    last_seen: float = 0.0
    info: dict = field(default_factory=dict, compare=False)

    @property
    def schedulable(self) -> bool:
        return self.state is State.ALIVE and self.offer != "none"


Listener = Callable[[Node, State | None], None]


def holds_layers(node: Node | None) -> bool:
    """May this Mac keep (not take) a layer range? A short heartbeat gap (SUSPECT)
    is tolerated: the step watchdog catches a Mac that is really gone."""
    return (node is not None and node.offer == "full"
            and node.state in (State.ALIVE, State.SUSPECT))


class Membership:
    def __init__(self, *, suspect_after_s=6.0, gone_after_s=30.0, retry_after_s=60.0,
                 clock=time.monotonic):
        if not 0 < suspect_after_s < gone_after_s:
            raise ValueError("Se requiere 0 < suspect_after_s < gone_after_s")
        self.suspect_after_s = suspect_after_s
        self.gone_after_s = gone_after_s
        self.retry_after_s = retry_after_s
        self._clock = clock
        self._nodes: dict[str, Node] = {}
        self._quarantine: dict[str, float] = {}  # node -> when a heartbeat may revive it
        self._lock = threading.RLock()
        self._listeners: list[Listener] = []

    def subscribe(self, listener: Listener) -> None:
        """`listener(node, previous_state)` after every state change, outside the lock."""
        self._listeners.append(listener)

    def _set(self, node: Node, changes: list) -> None:
        """Record `node`; queue a notification if its state or offer changed. Caller holds the lock."""
        old = self._nodes.get(node.id)
        self._nodes[node.id] = node
        if old is None or old.state is not node.state or old.offer != node.offer:
            changes.append((node, old.state if old else None))

    def _notify(self, changes: list) -> None:
        for node, previous in changes:
            for listener in self._listeners:
                listener(node, previous)

    def add_static(self, node_id: str, host: str, memory_bytes: int, label: str | None = None):
        changes: list = []
        with self._lock:
            self._set(Node(node_id, host, label or node_id, memory_bytes,
                           static=True, last_seen=self._clock()), changes)
        self._notify(changes)

    def heartbeat(self, node_id: str, *, host: str, memory_bytes: int, offer: str,
                  label: str | None = None, info: dict | None = None) -> Node:
        """An agent reported in. Returns the node as now recorded.

        A Mac whose stage failed stays GONE for `retry_after_s` even if its
        agent keeps reporting: a Mac that cannot start its stage (no SSH key,
        no memory, a broken install) must not be re-placed on every request.
        A static node (declared in the gateway config) is taken over only by an
        agent that reports its configured host: a join token alone must not
        redirect a stage, or claim the coordinator (whose host is "local").
        """
        if offer not in OFFERS:
            raise ValueError(f"offer inválido: {offer!r}")
        changes: list = []
        with self._lock:
            now = self._clock()
            old = self._nodes.get(node_id)
            if old is not None and old.static and old.host != host:
                raise ValueError(f"{node_id!r} es una Mac de la configuración con otro host")
            details = dict(info or {})
            if now < self._quarantine.get(node_id, 0.0):
                state = State.GONE
                details["reason"] = (old.info.get("reason") if old else None) or "falló hace poco"
            else:
                self._quarantine.pop(node_id, None)
                state = State.ALIVE if offer != "none" else State.DRAINING
            node = Node(node_id, host, label or (old.label if old else node_id), memory_bytes,
                        state=state, offer=offer, static=False, last_seen=now, info=details)
            self._set(node, changes)
        self._notify(changes)
        return node

    def mark_gone(self, node_id: str, reason: str = "") -> None:
        """A stage on this node failed. Heartbeats revive it after `retry_after_s`."""
        changes: list = []
        with self._lock:
            node = self._nodes.get(node_id)
            if node is not None:
                self._quarantine[node_id] = self._clock() + self.retry_after_s
                if node.state is not State.GONE:
                    self._set(replace(node, state=State.GONE,
                                      info={**node.info, "reason": reason}), changes)
        self._notify(changes)

    def revive(self, node_id: str) -> None:
        """Operator action: the Mac is fixed, use it again now."""
        changes: list = []
        with self._lock:
            self._quarantine.pop(node_id, None)
            node = self._nodes.get(node_id)
            if node is not None:
                self._set(replace(node, state=State.ALIVE, last_seen=self._clock()), changes)
        self._notify(changes)

    def tick(self) -> None:
        """Age agent-managed nodes. Call periodically (the server does, every second)."""
        changes: list = []
        with self._lock:
            now = self._clock()
            for node in list(self._nodes.values()):
                if node.static or node.state is State.GONE:
                    continue
                silent = now - node.last_seen
                if silent >= self.gone_after_s:
                    self._set(replace(node, state=State.GONE,
                                      info={**node.info, "reason": "sin heartbeat"}), changes)
                elif silent >= self.suspect_after_s and node.state is not State.SUSPECT:
                    self._set(replace(node, state=State.SUSPECT), changes)
        self._notify(changes)

    def get(self, node_id: str) -> Node | None:
        with self._lock:
            return self._nodes.get(node_id)

    def nodes(self) -> list[Node]:
        with self._lock:
            return list(self._nodes.values())

    def schedulable(self) -> list[Node]:
        return [n for n in self.nodes() if n.schedulable]
