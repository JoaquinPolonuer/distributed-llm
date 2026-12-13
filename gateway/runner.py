"""Run sessions on the pool and keep answers alive when a Mac leaves.

The runner owns the current engine and plan. For each session:

1. Pick the engine between answers: the preferred model if it fits on the
   Macs that are alive, else the next model of the fallback chain. A plan
   change (a Mac drained, came back, or left) is applied here, never in the
   middle of an answer.
2. Generate under a watchdog. A step slower than the deadline aborts the
   engine, so a Mac that vanishes without closing its connection (Wi-Fi off,
   lid closed) is detected in seconds instead of SSH's 45 s keepalive.
3. On `StageLost`: find which Macs are gone (the error names them, else
   probe every Mac in the plan), mark them in membership, re-plan from the
   survivors (the drafter takes over a lost range) or fall back to a smaller
   model, and continue from the committed tokens. The client only sees a
   pause, announced with a `recovering` status update.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .engine import Cancelled, Engine, EngineFactory, PlanRefused, StageLost
from .membership import Membership, holds_layers
from .placement import Plan, place
from .sessions import Failover, Session, Status

log = logging.getLogger(__name__)


class NoCapacity(Exception):
    """No model of the chain fits on the Macs that are alive."""


class Watchdog:
    """Calls `on_expire` once if `pet` is not called within the deadline."""

    def __init__(self, first_s: float, step_s: float, on_expire: Callable[[], None],
                 *, clock=time.monotonic):
        self._first_s = first_s
        self._step_s = step_s
        self._on_expire = on_expire
        self._clock = clock
        self._deadline = clock() + first_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.expired = False
        self._thread = threading.Thread(target=self._watch, name="step-watchdog", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def pet(self) -> None:
        with self._lock:
            self._deadline = self._clock() + self._step_s

    def _watch(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                left = self._deadline - self._clock()
            if left <= 0:
                self.expired = True
                self._on_expire()
                return
            self._stop.wait(min(left, 0.25))


@dataclass
class RunnerConfig:
    coordinator: str
    first_step_timeout_s: float = 180.0  # includes prefilling a long prompt
    step_timeout_s: float = 20.0
    max_failovers: int = 3


class Runner:
    def __init__(self, chain: list[EngineFactory], membership: Membership, config: RunnerConfig,
                 *, console=None, clock=time.monotonic):
        if not chain:
            raise ValueError("Se necesita al menos un modelo")
        self.chain = chain
        self.membership = membership
        self.config = config
        self.console = console
        self._clock = clock
        self.engine: Engine | None = None
        self.factory: EngineFactory | None = None
        # Set after a failure: the engine must be rebuilt even if the plan is unchanged.
        self._stale = False

    # -- engine selection -------------------------------------------------

    @property
    def plan(self) -> Plan | None:
        engine = self.engine
        return engine.plan if engine else None

    def models(self) -> list[str]:
        return [f.spec.name for f in self.chain]

    def warmup(self) -> None:
        """Prime only at startup. Recovery must get straight back to the answer."""
        engine = self.prepare()
        prime = getattr(engine, "prime_public_prefix", None)
        if prime is None:
            return
        try:
            with Watchdog(self.config.first_step_timeout_s, self.config.step_timeout_s,
                          engine.abort, clock=self._clock) as dog:
                prime()
            if dog.expired:
                raise TimeoutError("Se agotó el tiempo para preparar la plantilla")
        except Exception:
            # A partially written KV or a broken pipe cannot be handed over.
            self.close()
            raise

    def _choose(self, allowed: tuple[str, ...] = (),
                refused: frozenset = frozenset()) -> tuple[EngineFactory, Plan]:
        nodes = self.membership.nodes()
        for factory in self.chain:
            if (allowed and factory.spec.name not in allowed) or id(factory) in refused:
                continue
            previous = self.plan if factory is self.factory else None
            plan = place(factory.spec, nodes, self.config.coordinator, previous)
            if plan is not None:
                return factory, plan
        raise NoCapacity("Ningún modelo entra en las Macs disponibles")

    def prepare(self, allowed: tuple[str, ...] = ()) -> Engine:
        """Make sure the engine matches the best plan for the Macs alive now.

        `allowed` restricts the fallback chain to these model names (empty: any).
        """
        refused: set[int] = set()
        for _ in range(self.config.max_failovers + len(self.chain) + 1):
            factory, plan = self._choose(allowed, frozenset(refused))
            if (self.engine is not None and not self._stale
                    and factory is self.factory and plan is self.plan):
                return self.engine
            try:
                return self._switch(factory, plan)
            except PlanRefused as exc:
                log.info("%s no sirve el plan %s: %s", factory.spec.name, plan.describe(), exc)
                refused.add(id(factory))
            except StageLost as exc:
                # A Mac failed while loading: mark it and try the next plan.
                if not self._mark_lost(exc, plan):
                    raise NoCapacity(f"No se pudo cargar el modelo: {exc}") from exc
        raise NoCapacity("No se pudo cargar el modelo después de varios intentos")

    def _switch(self, factory: EngineFactory, plan: Plan) -> Engine:
        previous = self.engine if factory is self.factory else None
        if self.engine is not None and previous is None:
            self.engine.close()
        self.engine = None
        if self.console:
            self.console.plan(plan)
        try:
            engine = factory.build(plan, previous)
        finally:
            # The factory took over what it could reuse; stop the rest.
            if previous is not None:
                previous.close()
        self.engine, self.factory, self._stale = engine, factory, False
        if self.console:
            self.console.plan_ready(plan)
        return engine

    def refresh(self) -> None:
        """Between answers: give layers back to owners who returned.

        Called by the scheduler while the queue is empty, so a Mac whose owner
        came back does not keep the model in memory until the next request.
        """
        plan = self.plan
        if plan is None or all(holds_layers(self.membership.get(s.node)) for s in plan.stages):
            return
        try:
            self.prepare()
        except NoCapacity as exc:
            log.warning("Sin capacidad, se libera el modelo: %s", exc)
            self.close()

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    # -- failure handling -------------------------------------------------

    def _mark_lost(self, exc: StageLost, plan: Plan | None) -> tuple[str, ...]:
        lost = set(exc.nodes) - {self.config.coordinator}
        if not lost and plan is not None and self.factory is not None:
            # The error did not say which Mac: ask each one.
            for node_id in plan.nodes - {self.config.coordinator}:
                node = self.membership.get(node_id)
                if node is None or not self.factory.reachable(node):
                    lost.add(node_id)
        for node_id in lost:
            self.membership.mark_gone(node_id, str(exc))
        return tuple(sorted(lost))

    # -- sessions -----------------------------------------------------------

    def run(self, session: Session) -> None:
        """Generate the whole answer into `session`. Never raises."""
        session.started = time.monotonic()
        session.set_status(Status.RUNNING)
        failures = 0
        start = self._clock()
        if self.console:
            self.console.request_start(session)
        try:
            while not session.complete:
                if session.cancelled.is_set():
                    raise Cancelled()
                engine = self.prepare(session.allowed)
                if not session.models_used or session.models_used[-1][0] != engine.plan.model:
                    session.models_used.append((engine.plan.model, len(session.committed)))
                session.served_by |= engine.plan.nodes
                before = len(session.committed)
                try:
                    self._generate(engine, session)
                    break
                except StageLost as exc:
                    # Count failures in a row: an answer that keeps progressing
                    # between failovers is allowed to continue.
                    failures = failures + 1 if len(session.committed) == before else 1
                    self._recover(session, engine, exc, failures)
            reason = "stop" if session.committed and session.committed[-1] in session.eos_ids \
                else "length"
            session.finish(Status.DONE, reason=reason)
        except Cancelled:
            session.finish(Status.CANCELLED, error="cancelled")
        except NoCapacity as exc:
            session.finish(Status.FAILED, error=str(exc))
        except Exception as exc:  # noqa: BLE001  one bad answer must not stop the gateway
            log.exception("session %s failed", session.id)
            # The workers' pipes may be out of step: never reuse them.
            self._stale = True
            session.finish(Status.FAILED, error=f"{type(exc).__name__}: {exc}")
        finally:
            if self.console:
                self.console.request_end(session, self._clock() - start)

    def _generate(self, engine: Engine, session: Session) -> None:
        cfg = self.config

        def on_step(step, candidates, committed, events):
            dog.pet()
            if session.cancelled.is_set():
                raise Cancelled()
            session.commit(list(committed))
            if self.console:
                self.console.step(session, step, candidates, committed, events)

        with Watchdog(cfg.first_step_timeout_s, cfg.step_timeout_s, engine.abort,
                      clock=self._clock) as dog:
            try:
                engine.generate(session.prompt_ids + session.committed, session.remaining,
                                session.eos_ids, on_step)
            except (StageLost, EOFError, OSError) as exc:
                if session.cancelled.is_set() and not dog.expired:
                    raise Cancelled() from exc
                if dog.expired:
                    # The abort killed every worker, so the error names all of
                    # them. Blame nobody yet: _mark_lost probes each Mac instead.
                    raise StageLost("una etapa no respondió a tiempo") from exc
                if isinstance(exc, StageLost):
                    raise
                # A broken pipe or a half-written frame is a lost stage too.
                # Other errors (ValueError...) are bugs: retrying would not help.
                raise StageLost(f"{type(exc).__name__}: {exc}") from exc
            if dog.expired:
                raise StageLost("una etapa no respondió a tiempo")

    def _recover(self, session: Session, engine: Engine, exc: StageLost, failures: int) -> None:
        began = self._clock()
        self._stale = True
        session.set_status(Status.RECOVERING, reason=str(exc))
        lost = self._mark_lost(exc, engine.plan)
        if failures > self.config.max_failovers:
            raise NoCapacity(f"Demasiadas fallas seguidas ({failures}): {exc}")
        self.prepare(session.allowed)
        plan = self.plan
        failover = Failover(at_token=len(session.committed), lost=lost, plan=plan.describe(),
                            model=plan.model, gap_s=round(self._clock() - began, 3))
        session.failovers.append(failover)
        session.set_status(Status.RUNNING, failover=True)
        if self.console:
            self.console.failover(session, failover)
