"""Gateway events for the admin console (the stage dashboard).

Writes the same JSONL schema as `elastic.live`, so the existing dashboard
shows gateway traffic unchanged, plus three gateway events:

- `plan`: who holds which layers, after every (re)placement
- `failover`: an answer survived a Mac leaving (token index, gap, new plan)
- `fleet`: a Mac's membership state, offer and free memory (agents)
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from elastic.telemetry import Telemetry

from .membership import Node, State
from .placement import Plan

STATUS = {State.ALIVE: "up", State.DRAINING: "draining", State.SUSPECT: "suspect",
          State.GONE: "down"}
DRAFT_LANE = 3  # elastic.speculative records the dedicated drafter on lane 3


class Console:
    def __init__(self, path: Path, decode, *, coordinator: str, show_text: bool = False):
        # Prompts and answers are company data: only the owner may read the
        # event file, and text is masked unless the operator opts in (demos).
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600))
        os.chmod(path, 0o600)
        if not show_text:
            decode = _masked
        self._telemetry = Telemetry(path, lambda t: decode([t]), decode=decode)
        self._coordinator = coordinator
        self._show_text = show_text
        self._roles: dict[str, tuple[str, list | None]] = {}
        self._labels: dict[str, str] = {}
        self._status: dict[str, str] = {}  # last membership status per node
        self._lock = threading.Lock()

    def close(self) -> None:
        self._telemetry.close()

    # -- fleet -------------------------------------------------------------

    def node_changed(self, node: Node, previous: State | None) -> None:
        with self._lock:
            self._labels[node.id] = node.label
            self._status[node.id] = STATUS[node.state]
            role, layers = self._roles.get(node.id, ("standby", None))
            if node.id == self._coordinator:
                role = "coordinator"
            self._telemetry.node(node.id, STATUS[node.state], role=role, label=node.label,
                                 layers=layers, ram_gb=round(node.memory_bytes / 2**30, 1))
            self._telemetry.emit("fleet", node=node.id, state=node.state.value, offer=node.offer,
                                 memory_gb=round(node.memory_bytes / 2**30, 1),
                                 previous=previous.value if previous else None)

    def plan(self, plan: Plan) -> None:
        with self._lock:
            roles = {s.node: ("coordinator" if s.node == self._coordinator else "target",
                              [s.start, s.stop]) for s in plan.stages}
            if plan.drafter:
                roles[plan.drafter] = ("drafter", None)
            for node_id in set(self._roles) - set(roles):
                roles[node_id] = ("standby", None)
            self._roles = roles
            lanes = {i: s.node for i, s in enumerate(plan.stages)}
            if plan.drafter:
                lanes[DRAFT_LANE] = plan.drafter
            self._telemetry.set_lanes(lanes)
            self._telemetry.emit(
                "plan", model=plan.model, generation=plan.generation, reason=plan.reason,
                stages=[dict(node=s.node, layers=[s.start, s.stop]) for s in plan.stages],
                drafter=plan.drafter, moved=list(plan.moved))
            in_plan = plan.nodes
            for node_id, (role, layers) in roles.items():
                if node_id not in in_plan:
                    status = self._status.get(node_id, "up")  # a spare keeps its own state
                else:
                    status = "joining" if node_id in plan.moved else "up"
                self._telemetry.node(node_id, status, role=role,
                                     label=self._labels.get(node_id, node_id), layers=layers)

    def plan_ready(self, plan: Plan) -> None:
        """The Macs that loaded new layers are serving."""
        with self._lock:
            for node_id in plan.moved:
                role, layers = self._roles.get(node_id, ("target", None))
                self._telemetry.node(node_id, "up", role=role,
                                     label=self._labels.get(node_id, node_id), layers=layers)

    # -- answers -------------------------------------------------------------

    def request_start(self, session) -> None:
        mode = "speculative" if self._roles and any(r == "drafter" for r, _ in
                                                    self._roles.values()) else "serial"
        self._telemetry.request_start(
            prompt=session.preview if self._show_text else None, k=0, mode=mode,
            model=session.model, prompt_tokens=len(session.prompt_ids), team=session.team)

    def step(self, session, step, candidates, committed, events) -> None:
        self._telemetry.on_step(step, candidates, committed, events)

    def failover(self, session, failover) -> None:
        self._telemetry.emit("failover", request=session.id, at_token=failover.at_token,
                             lost=list(failover.lost), plan=failover.plan,
                             model=failover.model, gap_s=failover.gap_s)

    def request_end(self, session, total_s: float) -> None:
        self._telemetry.request_end(dict(ids=session.committed, decode_s=total_s,
                                         total_s=total_s))


def _masked(ids) -> str:
    """One dot per token: the console still shows the pace, never the words."""
    return "·" * len(ids)
