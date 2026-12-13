"""What the runner needs from an inference backend, and nothing more.

An `EngineFactory` knows one model: its `ModelSpec` for placement, how to
check a Mac is reachable, and how to start an `Engine` for a `Plan`. An
`Engine` is a loaded pipeline that continues greedy generation from any
prefix and reports every verification through `on_step`, the same observer
signature as `elastic.speculative.decode`:

    on_step(step: dict, candidates: list[int], committed: list[int], events: list)

`committed` holds the target-verified tokens of that step, the only ones a
client ever sees. If a Mac leaves mid-answer the engine raises `StageLost`;
the runner then re-plans and calls `generate` again on a new engine with the
longer prefix, so engines need no recovery logic of their own.
"""
from __future__ import annotations

from typing import Callable, Protocol

from .membership import Node
from .placement import ModelSpec, Plan

OnStep = Callable[[dict, list, list, list], None]


class StageLost(Exception):
    """A stage or the drafter stopped answering. `nodes` names it when known."""

    def __init__(self, message: str, nodes: tuple[str, ...] = ()):
        super().__init__(message)
        self.nodes = tuple(nodes)


class PlanRefused(Exception):
    """This factory cannot serve this plan (it serves a fixed, already loaded layout).

    Not a lost Mac: the runner tries the next model of the chain instead.
    """


class Cancelled(Exception):
    """The client went away; stop generating."""


class Engine(Protocol):
    plan: Plan

    def generate(self, prefix: list[int], limit: int, eos: frozenset[int],
                 on_step: OnStep) -> None:
        """Greedy-continue `prefix` for up to `limit` tokens or until EOS.

        Raises StageLost if a Mac leaves. Exceptions raised by `on_step`
        (Cancelled) propagate unchanged.
        """

    def abort(self) -> None:
        """Thread-safe. Make a blocked `generate` fail fast with StageLost."""

    def close(self) -> None:
        """Stop every process this engine started and did not hand over."""


class EngineFactory(Protocol):
    spec: ModelSpec

    def build(self, plan: Plan, previous: Engine | None = None) -> Engine:
        """Start the pipeline for `plan`. May take over live stages of `previous`."""

    def reachable(self, node: Node) -> bool:
        """A quick liveness probe (SSH `true`, or the agent's last heartbeat)."""


class Tokenizer(Protocol):
    eos_ids: frozenset[int]

    def encode_chat(self, messages: list[dict]) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...
