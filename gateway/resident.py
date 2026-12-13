"""Serve a pipeline that is already loaded, with the runner's failover.

The hackathon pilot loads the 72B and its drafter once, with
`elastic.ab.target_pipeline` and `elastic.ab.draft_pipeline`, and keeps them
in memory. `ResidentFactory` hands that pipeline to `gateway.runner.Runner`
as an ordinary `EngineFactory`, so nothing is loaded twice and the runner
still watches every step, catches a lost stage, re-plans and resumes from the
committed tokens.

The factory serves exactly the layout that is loaded. It never starts or
downloads anything. A resident worker that died raises `StageLost` naming its
Mac, so the runner marks it gone; any other layout raises `PlanRefused`, so
the runner moves on. Either way the next model of the chain (`--fallback`)
continues the answer. Use it as the
first factory of the chain, with the same `.cluster/gateway.json` memory
values that make the planner reproduce the loaded layout (see the README).

    with target_pipeline("A", hosts) as (target, ranges), \\
         draft_pipeline("A", hosts, folder) as (draft, _):
        from elastic.prefix import public_chat_prefix
        factory = ResidentFactory(spec, target, draft,
                                  public_prefix=public_chat_prefix(tokenizer.encode_chat),
                                  stages=[("coordinator", 0, 21), ("chiara", 21, 54),
                                          ("martin", 54, 80)], drafter="m5")
        runner = Runner([factory, *fallbacks], membership, config, console=console)

The stage processes belong to the pilot's `with` blocks: `close()` leaves
them running. `abort()` (the runner's watchdog) kills them, like
`MlxEngine.abort`, because a stage that stopped answering cannot be trusted
with the next request. After that the loaded layout is gone: the factory
refuses every plan, and the runner probes each Mac over SSH to blame only the
ones that really stopped answering (killing the workers proves nothing).
"""
from __future__ import annotations

import subprocess
from typing import Callable

from .engine import PlanRefused, StageLost
from .membership import Node
from .placement import ModelSpec, Plan


def _call(fn):
    return fn()


def ssh_probe(node: Node) -> bool:
    """The Mac answers SSH: the same liveness test as MlxFactory.reachable."""
    if node.host == "local":
        return True
    from elastic.cluster import ssh_options, validate
    try:
        validate(node.host)
        result = subprocess.run([*ssh_options(), "--", node.host, "true"],
                                capture_output=True, timeout=10)
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


class ResidentEngine:
    """The loaded pipeline, serving one plan."""

    def __init__(self, plan: Plan, factory: "ResidentFactory", use_drafter: bool):
        self.plan = plan
        self._factory = factory
        self._use_drafter = use_drafter

    def prime_public_prefix(self):
        prime = getattr(self._factory.target, "prime_public_prefix", None)
        if prime is not None:
            try:
                self._factory.run_on(prime)
            except Exception:
                # close() leaves pilot-owned workers alive. A broken exchange
                # must not be reused for the next request.
                self._factory.aborted = True
                raise

    def generate(self, prefix, limit, eos, on_step):
        f = self._factory
        draft = f.draft if self._use_drafter else None
        k = f.k if draft is not None else 0
        mode = f.mode if draft is not None else "serial"

        def run():
            f.decode(f.target, draft, list(prefix), set(eos), limit, k, mode=mode, trace=True,
                     on_step=on_step)

        try:
            f.run_on(run)
        except (EOFError, OSError, ValueError) as exc:
            # Same rule as MlxEngine: a pipe error or a dead worker is a lost stage;
            # a ValueError with every worker alive is a bug, not a failover.
            lost = f.exited(self._use_drafter)
            if lost or isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
                raise StageLost(f"{type(exc).__name__}: {exc}", lost) from exc
            raise

    def abort(self):
        self._factory.kill(self._use_drafter)

    def close(self):
        """The processes belong to the pilot: leave them running."""


class ResidentFactory:
    def __init__(self, spec: ModelSpec, target, draft, *, stages: list[tuple[str, int, int]],
                 drafter: str | None = None, k: int = 4, mode: str = "branches",
                 public_prefix: tuple[int, ...] = (),
                 decode: Callable | None = None, run_on: Callable = _call,
                 probe: Callable[[Node], bool] = ssh_probe):
        """`target.stages[1:]` and `draft` expose `.process` (a Popen).

        `stages` names the Mac of each target stage and its layer range
        [start, stop), in pipeline order; the first is the coordinator.
        `run_on(fn)` runs `fn` where MLX must run (the pilot's MLX thread)
        and returns when it finishes.
        """
        if len(stages) != len(target.stages):
            raise ValueError("stages tiene que nombrar cada etapa del pipeline cargado")
        if (draft is None) != (drafter is None):
            raise ValueError("drafter y draft van juntos")
        if decode is None:
            from elastic.speculative import decode
        self.spec = spec
        self.target = target
        if public_prefix:
            target.set_public_prefix(public_prefix)
        self.draft = draft
        self.stages = [tuple(s) for s in stages]
        self.drafter = drafter
        self.k = k
        self.mode = mode
        self.decode = decode
        self.run_on = run_on
        self.probe = probe
        self.aborted = False  # watchdog abort or a failed exchange during warmup

    # -- processes ---------------------------------------------------------

    def _workers(self, with_drafter: bool) -> list[tuple[str, object]]:
        workers = [(node, stage.process)
                   for (node, _, _), stage in zip(self.stages[1:], self.target.stages[1:])]
        if with_drafter and self.draft is not None:
            workers.append((self.drafter, self.draft.process))
        return workers

    def exited(self, with_drafter: bool = True) -> tuple[str, ...]:
        """Macs whose worker process ended (SSH session closed or process killed)."""
        lost = []
        for node, process in self._workers(with_drafter):
            try:
                process.wait(timeout=0.5)
                lost.append(node)
            except subprocess.TimeoutExpired:
                pass
        return tuple(lost)

    def kill(self, with_drafter: bool = True) -> None:
        self.aborted = True
        for _, process in self._workers(with_drafter):
            try:
                process.kill()
            except OSError:
                pass

    # -- EngineFactory -----------------------------------------------------

    def build(self, plan: Plan, previous=None) -> ResidentEngine:
        layout = [(s.node, s.start, s.stop) for s in plan.stages]
        if self.aborted:
            raise PlanRefused("el pipeline cargado se interrumpió")
        if layout != self.stages:
            # Only this layout is in memory, and loading another one is not this
            # factory's job: the runner tries the next model of the chain.
            raise PlanRefused(f"el reparto cargado es otro: {self.stages}")
        dead = tuple(n for n, p in self._workers(False) if p.poll() is not None)
        if dead:
            raise StageLost("etapas cargadas que ya no corren", dead)
        use_drafter = (plan.drafter is not None and plan.drafter == self.drafter
                       and self.draft.process.poll() is None)
        return ResidentEngine(plan, self, use_drafter)

    def reachable(self, node: Node) -> bool:
        """Probe the Mac itself: after a watchdog abort every worker is dead anyway."""
        return self.probe(node)
