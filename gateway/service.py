"""The gateway as one object: auth, quotas, queue, runner, audit, fleet.

`Gateway` is a facade the HTTP layer calls. It holds no HTTP code, so tests
drive it directly. Threads: the HTTP server's handler threads call
`submit`; one scheduler thread runs answers; one ticker thread ages agent
heartbeats.
"""
from __future__ import annotations

import hmac
import json
import logging
import re
import threading
import time
from dataclasses import dataclass

from elastic.cluster import validate as validate_host

from .audit import AuditLog
from .auth import AuthError, Forbidden, KeyStore, Limits, Team, digest
from .membership import Membership, OFFERS
from .openai_api import ChatRequest
from .runner import Runner
from .scheduler import QueueFull, Scheduler
from .sessions import Session, SessionStore, Status, TextAssembler

log = logging.getLogger(__name__)
AUTO = "auto"
NODE_ID = re.compile(r"[\w.-]{1,64}", re.ASCII)
MAX_NODE_MEMORY = 1 << 40  # 1 TiB: no Mac lends more; bigger is a bogus report


@dataclass(frozen=True)
class Settings:
    default_max_tokens: int = 256
    max_tokens_limit: int = 1024
    agent_token_sha256: str = ""  # sha256 of the join token agents present
    admin_key_sha256: str = ""  # sha256 of the admin console key
    heartbeat_s: float = 2.0


class Gateway:
    def __init__(self, *, keys: KeyStore, limits: Limits, audit: AuditLog, runner: Runner,
                 membership: Membership, tokenizer, settings: Settings, console=None):
        self.keys = keys
        self.limits = limits
        self.audit = audit
        self.runner = runner
        self.membership = membership
        self.tokenizer = tokenizer
        self.settings = settings
        self.console = console
        self.sessions = SessionStore()
        self.scheduler = Scheduler(runner.run, on_done=self._finished, on_idle=runner.refresh)
        self._stop = threading.Event()
        self._ticker = threading.Thread(target=self._tick, name="membership", daemon=True)

    # -- lifecycle -----------------------------------------------------------

    def start(self, *, warm: bool = True) -> None:
        if warm:
            # Load the model before the first request, so the first user waits for nothing.
            try:
                self.runner.prepare()
            except Exception as exc:  # noqa: BLE001  serve anyway; requests will retry
                log.warning("No se pudo cargar el modelo al iniciar: %s", exc)
        self.scheduler.start()
        self._ticker.start()

    def stop(self) -> None:
        self._stop.set()
        for session in self.sessions.active():
            session.cancelled.set()
        self.scheduler.stop()
        self.runner.close()

    def _tick(self) -> None:
        while not self._stop.wait(1.0):
            self.membership.tick()

    # -- auth ------------------------------------------------------------------

    def team(self, authorization: str | None) -> Team:
        return self.keys.authenticate(authorization)

    def _secret_ok(self, authorization: str | None, expected_sha256: str) -> bool:
        if not expected_sha256 or not authorization or authorization[:7].lower() != "bearer ":
            return False
        return hmac.compare_digest(digest(authorization[7:].strip()), expected_sha256)

    def check_admin(self, authorization: str | None) -> None:
        if not self._secret_ok(authorization, self.settings.admin_key_sha256):
            raise AuthError("Admin key required")

    def check_agent(self, authorization: str | None) -> None:
        if not self._secret_ok(authorization, self.settings.agent_token_sha256):
            raise AuthError("Invalid join token")

    # -- answers -----------------------------------------------------------------

    def models(self, team: Team | None = None) -> list[str]:
        names = [AUTO, *self.runner.models()]
        return [n for n in names if team is None or n == AUTO or team.may_use(n)]

    def submit(self, team: Team, request: ChatRequest,
               idempotency_key: str | None = None) -> Session:
        """Validate, rate-limit and queue a request. Returns its session."""
        chain = self.runner.models()
        if request.model != AUTO and request.model not in chain:
            raise Forbidden(f"Unknown model {request.model!r}")
        if request.model != AUTO and not team.may_use(request.model):
            raise Forbidden(f"Team {team.name} may not use {request.model}")
        # The fallback chain from the requested model on, minus what this team
        # may not use. The response names the model that actually answered.
        first = 0 if request.model == AUTO else chain.index(request.model)
        allowed = tuple(m for m in chain[first:] if team.may_use(m))
        if not allowed:
            raise Forbidden(f"Team {team.name} may not use any model")
        if idempotency_key:
            existing = self.sessions.get_idempotent(team.name, idempotency_key)
            if existing is not None and existing.status is Status.FAILED:
                self.sessions.discard(existing)  # a retry after a failure is a fresh try
            elif existing is not None:
                return existing
        self.limits.admit(team)
        prompt = self.tokenizer.encode_chat(request.messages)
        session = Session(team=team.name, priority=team.priority, model=request.model,
                          prompt_ids=prompt, max_tokens=request.max_tokens,
                          eos_ids=frozenset(self.tokenizer.eos_ids),
                          assembler=TextAssembler(self.tokenizer.decode),
                          preview=request.preview, allowed=allowed)
        session, created = self.sessions.add(session, idempotency_key)
        if created:
            try:
                ahead = self.scheduler.submit(session)
            except QueueFull:
                self.sessions.discard(session)  # a retry must not inherit the failure
                session.finish(Status.FAILED, error="queue full")
                raise
            self.audit.record("request", session=session.id, team=team.name,
                              model=request.model, prompt_tokens=len(prompt),
                              max_tokens=request.max_tokens, queued_behind=ahead)
        return session

    def _finished(self, session: Session) -> None:
        team = next((t for t in self.keys.teams if t.name == session.team), None)
        # An answer cancelled in the queue or failed before its first token cost nothing.
        if team is not None and (session.committed or session.status is Status.DONE):
            self.limits.charge(team, len(session.prompt_ids) + len(session.committed))
        self.audit.record(
            "answer", session=session.id, team=session.team, status=session.status.value,
            completion_tokens=len(session.committed), served_by=sorted(session.served_by),
            models=[m for m, _ in session.models_used],
            failovers=[dict(at_token=f.at_token, lost=list(f.lost), gap_s=f.gap_s)
                       for f in session.failovers],
            error=session.error)

    # -- agents --------------------------------------------------------------------

    def heartbeat(self, report: dict) -> dict:
        """An agent reports in. Returns the role the plan gives that Mac."""
        node_id = report.get("node_id")
        host = report.get("host")
        memory = report.get("memory_bytes")
        offer = report.get("offer")
        if not (isinstance(node_id, str) and NODE_ID.fullmatch(node_id)
                and isinstance(host, str) and len(host) <= 255
                and isinstance(memory, int) and not isinstance(memory, bool)
                and 0 <= memory <= MAX_NODE_MEMORY and offer in OFFERS):
            raise ValueError("Heartbeat inválido")
        # The host ends up on an ssh command line: only user@host or an alias.
        # "local" would run stages on the gateway Mac itself.
        validate_host(host)
        if host == "local":
            raise ValueError("Heartbeat inválido")
        before = self.membership.get(node_id)
        node = self.membership.heartbeat(node_id, host=host, memory_bytes=memory, offer=offer,
                                         label=_short_text(report.get("label")),
                                         info=_small_dict(report.get("info")))
        if before is None:
            self.audit.record("node_joined", node=node_id, host=host, label=node.label)
        elif before.host != host:
            self.audit.record("node_host_changed", node=node_id, old=before.host, host=host)
        plan = self.runner.plan
        role, layers = "standby", None
        if plan is not None:
            for stage in plan.stages:
                if stage.node == node_id:
                    role, layers = "stage", [stage.start, stage.stop]
            if plan.drafter == node_id:
                role = "drafter"
        return dict(state=node.state.value, role=role, layers=layers,
                    heartbeat_s=self.settings.heartbeat_s,
                    plan_generation=plan.generation if plan else None)

    # -- admin -------------------------------------------------------------------

    def state(self) -> dict:
        plan = self.runner.plan
        current = self.scheduler.current
        return {
            "time": time.time(),
            "plan": None if plan is None else dict(
                model=plan.model, generation=plan.generation, reason=plan.reason,
                stages=[dict(node=s.node, start=s.start, stop=s.stop) for s in plan.stages],
                drafter=plan.drafter),
            "nodes": [dict(id=n.id, label=n.label, host=n.host, state=n.state.value,
                           offer=n.offer, memory_gb=round(n.memory_bytes / 2**30, 1),
                           static=n.static) for n in self.membership.nodes()],
            "queue": len(self.scheduler.queue),
            "current": None if current is None else dict(
                id=current.id, team=current.team, status=current.status.value,
                tokens=len(current.committed)),
            "recent": [dict(id=s.id, team=s.team, status=s.status.value,
                            tokens=len(s.committed), failovers=len(s.failovers))
                       for s in self.sessions.recent(20)],
            "usage": self.limits.usage(),
        }


def _short_text(value, limit: int = 64) -> str | None:
    return value[:limit] if isinstance(value, str) and value.strip() else None


def _small_dict(value, limit: int = 4096) -> dict:
    """Agent diagnostics are shown in the console: keep them small and plain."""
    if not isinstance(value, dict):
        return {}
    try:
        return value if len(json.dumps(value)) <= limit else {}
    except (TypeError, ValueError):
        return {}
