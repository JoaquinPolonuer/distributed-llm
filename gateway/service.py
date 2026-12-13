"""The gateway as one object: auth, quotas, queue, runner, audit, fleet.

`Gateway` is a facade the HTTP layer calls. It holds no HTTP code, so tests
drive it directly. Threads: the HTTP server's handler threads call
`submit`; one scheduler thread runs answers; one ticker thread ages agent
heartbeats and adds each Mac's online and lending time to the ledger.

A caller is a team key (a service) or a person's key; either way the team's
limits apply and the ledger records the person, if any.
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
from . import admin
from .audit import AuditCheck
from .auth import AuthError, Forbidden, KeyStore, Limits, NotFound, Team, bearer_digest, digest
from .ledger import Database, Ledger
from .membership import Membership, OFFERS, State
from .openai_api import ChatRequest
from .people import People, Person, clean_name
from .runner import Runner
from .scheduler import QueueFull, Scheduler
from .sessions import Session, SessionStore, Status, TextAssembler

log = logging.getLogger(__name__)
AUTO = "auto"
NODE_ID = re.compile(r"[\w.-]{1,64}", re.ASCII)
MAX_PENDING = 50  # unapproved sign-ups kept at once: a leaked join token cannot flood the list
MAX_NODE_MEMORY = 1 << 40  # 1 TiB: no Mac lends more; bigger is a bogus report


@dataclass(frozen=True)
class Settings:
    default_max_tokens: int = 256
    max_tokens_limit: int = 1024
    agent_token_sha256: str = ""  # sha256 of the join token agents present
    admin_key_sha256: str = ""  # sha256 of the admin console key
    heartbeat_s: float = 2.0
    # A new Mac whose agent reports its owner gets a personal key in this team.
    employee_team: str = "oficina"
    issue_keys: bool = True
    # A new Mac's owner waits for an admin's approval in the panel (once per Mac).
    approve_new_people: bool = True
    track_every_s: float = 5.0


@dataclass(frozen=True)
class Caller:
    team: Team
    person: Person | None = None  # None for a team (service) key


class Gateway:
    def __init__(self, *, keys: KeyStore, limits: Limits, audit: AuditLog, runner: Runner,
                 membership: Membership, tokenizer, settings: Settings, console=None,
                 db: Database | None = None, clock=time.time, monotonic=time.monotonic):
        db = db or Database(":memory:")
        self.people = People(db, clock=clock)
        self.ledger = Ledger(db, clock=clock)
        self._clock = clock
        self._monotonic = monotonic
        self._audit_check = AuditCheck(audit.path)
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
        last = self._monotonic()
        while not self._stop.wait(1.0):
            self.membership.tick()
            now = self._monotonic()
            if now - last >= self.settings.track_every_s:
                try:
                    self.track_nodes(now - last)
                except Exception:  # noqa: BLE001  the ledger must not stop membership
                    log.exception("no se pudo registrar el tiempo de las Macs")
                last = now

    def track_nodes(self, elapsed_s: float) -> None:
        """Add `elapsed_s` of online/lending time to every Mac that is up."""
        # Lending: the owner policy offers this Mac's memory (full, or light for drafting).
        rows = [dict(id=n.id, label=n.label, host=n.host,
                     online=n.state in (State.ALIVE, State.DRAINING), lending=n.schedulable)
                for n in self.membership.nodes()]
        self.ledger.track_nodes(rows, elapsed_s)

    # -- auth ------------------------------------------------------------------

    def caller(self, authorization: str | None) -> Caller:
        """A team key or a person's key -> Caller, or AuthError."""
        presented = bearer_digest(authorization)
        team = self.keys.find(presented)
        if team is not None:
            return Caller(team)
        person = self.people.by_digest(presented)
        return Caller(self.keys.team(person.team), person)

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

    def submit(self, caller: Caller, request: ChatRequest,
               idempotency_key: str | None = None) -> Session:
        """Validate, rate-limit and queue a request. Returns its session."""
        team, person = caller.team, caller.person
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
        # Idempotency keys are per caller: two people of a team never share an answer.
        owner = f"{team.name}/{person.id}" if person else team.name
        if idempotency_key:
            existing = self.sessions.get_idempotent(owner, idempotency_key)
            if existing is not None and existing.status is Status.FAILED:
                self.sessions.discard(existing)  # a retry after a failure is a fresh try
            elif existing is not None:
                return existing
        self.limits.admit(team, self.ledger.spent_today(team=team.name))
        prompt = self.tokenizer.encode_chat(request.messages)
        max_tokens = team.answer_limit(request.max_tokens)
        session = Session(team=team.name, priority=team.priority, model=request.model,
                          prompt_ids=prompt, max_tokens=max_tokens,
                          eos_ids=frozenset(self.tokenizer.eos_ids),
                          assembler=TextAssembler(self.tokenizer.decode),
                          preview=request.preview, allowed=allowed,
                          person=person.id if person else None)
        session, created = self.sessions.add(session, idempotency_key, owner=owner)
        if created:
            try:
                ahead = self.scheduler.submit(session)
            except QueueFull:
                self.sessions.discard(session)  # a retry must not inherit the failure
                session.finish(Status.FAILED, error="queue full")
                raise
            self.audit.record("request", session=session.id, team=team.name,
                              person=session.person, model=request.model, prompt_tokens=len(prompt),
                              max_tokens=max_tokens, queued_behind=ahead)
        return session

    def _finished(self, session: Session) -> None:
        # An answer cancelled in the queue or failed before its first token cost nothing.
        charged = (len(session.prompt_ids) + len(session.committed)
                   if session.committed or session.status is Status.DONE else 0)
        # The ledger and the audit log are written independently: one failing
        # (a busy database, a full disk) must not lose the other.
        try:
            self.ledger.record_answer(
                id=session.id, person=session.person, team=session.team,
                model=session.served_model, prompt_tokens=len(session.prompt_ids),
                completion_tokens=len(session.committed), charged=charged,
                status=session.status.value, failovers=len(session.failovers),
                served_by=sorted(session.served_by), seconds=session.generation_s,
                wait_s=session.wait_s)
        except Exception:  # noqa: BLE001
            log.exception("no se pudo registrar el consumo de %s", session.id)
        self.audit.record(
            "answer", session=session.id, team=session.team, person=session.person,
            status=session.status.value,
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
        owner = _owner(report.get("owner"))
        secret = report.get("node_secret")
        secret = secret if isinstance(secret, str) and 16 <= len(secret) <= 128 else None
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
        person, personal_key = self._personal_key(node_id, owner, secret,
                                                  has_key=report.get("has_key") is not False)
        plan = self.runner.plan
        role, layers = "standby", None
        if plan is not None:
            for stage in plan.stages:
                if stage.node == node_id:
                    role, layers = "stage", [stage.start, stage.stop]
            if plan.drafter == node_id:
                role = "drafter"
        answer = dict(state=node.state.value, role=role, layers=layers,
                      heartbeat_s=self.settings.heartbeat_s,
                      plan_generation=plan.generation if plan else None)
        if person is not None:
            answer["person_status"] = person.status
        if personal_key:
            answer["personal_key"] = personal_key  # once: the agent stores it
        return answer

    def _personal_key(self, node_id: str, owner: str | None, secret: str | None, *,
                      has_key: bool) -> tuple[Person | None, str | None]:
        """(the Mac's person, a key to deliver now or None).

        Only a heartbeat that proves the Mac's secret receives a key, so the
        join token alone never yields one. A new Mac's owner is registered
        pending (or approved, if approval is off).
        """
        if secret is None:
            return None, None  # an agent without a Mac secret: compute only
        secret_sha256 = digest(secret)
        person = self.people.for_node(node_id)
        if person is None:
            if not (owner and self.settings.issue_keys):
                return None, None
            approved = not self.settings.approve_new_people
            if not approved and self.people.pending_count() >= MAX_PENDING:
                log.warning("demasiadas altas pendientes; no se registra %s", node_id)
                return None, None
            try:
                person = self.people.register_node(owner, self.settings.employee_team, node_id,
                                                   secret_sha256, approved=approved)
            except ValueError:
                return self.people.for_node(node_id), None  # a parallel heartbeat won
            self.audit.record("person_registered", person=person.id, name=person.name,
                              team=person.team, node=node_id, status=person.status)
        key = self.people.deliver(person.id, secret_sha256, has_key=has_key)
        if key:
            self.audit.record("key_delivered", person=person.id, node=node_id)
            person = self.people.get(person.id)
        return person, key

    # -- admin actions (each one audited) ----------------------------------------

    def revive(self, node_id: str) -> None:
        if self.membership.get(node_id) is None:
            raise NotFound(node_id)
        self.membership.revive(node_id)
        self.audit.record("admin_revive", node=node_id)

    def revoke(self, person_id: str) -> Person:
        person = self._person_action(self.people.revoke, person_id)
        self.audit.record("admin_revoke", person=person_id, name=person.name)
        return person

    def reissue(self, person_id: str) -> Person:
        person = self._person_action(self.people.request_reissue, person_id)
        self.audit.record("admin_reissue", person=person_id, node=person.node_id)
        return person

    def approve(self, person_id: str) -> Person:
        """Approve a pending person, or reactivate a revoked one."""
        person = self._person_action(self.people.approve, person_id)
        self.audit.record("admin_approve", person=person_id, name=person.name,
                          node=person.node_id)
        return person

    @staticmethod
    def _person_action(action, person_id: str) -> Person:
        try:
            return action(person_id)
        except KeyError:
            raise NotFound(person_id) from None

    def simulated(self, action: str, node_id: str) -> None:
        self.audit.record("admin_simulate", change=action, node=node_id)

    # -- admin views ---------------------------------------------------------------

    def _people_by_id(self) -> dict:
        return {p.id: p for p in self.people.all()}

    def admin_people(self) -> dict:
        people = self.people.all()
        labels = {n.id: n.label for n in self.membership.nodes()}
        labels.update({r["id"]: r["label"] for r in self.ledger.known_nodes()
                       if r["id"] not in labels})
        return dict(people=admin.people_view(people, self.ledger.usage("person", 1), labels))

    def admin_usage(self, days: int) -> dict:
        if not 1 <= days <= 366:
            raise ValueError("days debe estar entre 1 y 366")
        teams = {t.name: t for t in self.keys.teams}
        people = self._people_by_id()
        for p in people.values():
            teams.setdefault(p.team, self.keys.team(p.team))
        return admin.usage_view(self.ledger.usage("person", days), self.ledger.usage("team", days),
                                people, teams, days)

    def admin_nodes(self) -> dict:
        owners = {p.node_id: p for p in self.people.all() if p.node_id}
        rows = admin.nodes_view(self.membership.nodes(), self.ledger.known_nodes(),
                                self.runner.plan, owners, self.ledger.contribution(1),
                                self.ledger.contribution(7), now_wall=self._clock(),
                                now_mono=self._monotonic())
        return dict(nodes=rows)

    def admin_activity(self) -> dict:
        current = self.scheduler.current
        failovers = [dict(session=s.id, team=s.team, person=s.person, at_token=f.at_token,
                          lost=list(f.lost), gap_s=f.gap_s, plan=f.plan)
                     for s in self.sessions.recent(200) for f in s.failovers][-10:]
        return dict(
            plan=admin.plan_view(self.runner.plan),
            queue=len(self.scheduler.queue),
            current=None if current is None else dict(
                id=current.id, team=current.team, person=current.person,
                status=current.status.value, tokens=len(current.committed)),
            answers=admin.answers_view(self.ledger.recent(30), self._people_by_id()),
            failovers=failovers,
            audit=self.audit_status())

    def audit_status(self) -> dict:
        """The audit chain's state, checking only what was appended since last time."""
        return self._audit_check.status()

    # -- admin -------------------------------------------------------------------

    def state(self) -> dict:
        plan = self.runner.plan
        recent = self.limits.requests_last_minute()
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
            "usage": {name: dict(tokens_today=self.ledger.spent_today(team=name),
                                 requests_last_minute=recent.get(name, 0))
                      for name in sorted({t.name for t in self.keys.teams} | recent.keys())},
        }


def _owner(value) -> str | None:
    """The owner's name, or None if missing or unusable: never a reason to drop a Mac."""
    if not isinstance(value, str):
        return None
    try:
        return clean_name(value[:MAX_NAME_INPUT])
    except ValueError:
        return None


MAX_NAME_INPUT = 64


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
