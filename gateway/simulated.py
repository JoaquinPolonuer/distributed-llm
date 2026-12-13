"""A simulated pipeline: same interfaces as the Macs, no MLX.

Used by the tests and by `python -m gateway serve --simulate` to develop the
console or rehearse the demo without the cluster. "Unplugging" a simulated
Mac (`unplug(node_id)`) makes the stage on it fail on its next step, exactly
like a lost SSH session.

The simulated model is deterministic: the next token is a function of the
whole sequence, so an answer resumed after a failover is identical to one
that never failed, which is what the tests assert.
"""
from __future__ import annotations

import threading
import time

from .engine import StageLost
from .membership import Node
from .placement import ModelSpec, Plan

GiB = 2**30


END_OF_PROMPT = 2


def next_token(sequence: list[int], vocab: int, eos: int) -> int:
    """Deterministic toy model: about 40 to 80 tokens of letters, then EOS."""
    h = 0
    for t in sequence[-16:]:
        h = (h * 1_000_003 + t) % 2_147_483_647
    answered = len(sequence) - 1 - max(
        (i for i, t in enumerate(sequence) if t == END_OF_PROMPT), default=-1)
    if answered >= 40 and h % 7 == 0:
        return eos
    return 97 + h % (vocab - 97)


class WordTokenizer:
    """Tokens 97..122 are letters; every fifth token adds a space. EOS is 0."""

    eos_ids = frozenset({0})
    vocab = 123

    def encode_chat(self, messages: list[dict]) -> list[int]:
        text = " ".join(str(m.get("content", "")) for m in messages)
        return [1] + [97 + (ord(c) % 26) for c in text if not c.isspace()][:256] + [END_OF_PROMPT]

    def decode(self, ids: list[int]) -> str:
        out = []
        for i, t in enumerate(ids):
            if 97 <= t <= 122:
                out.append(chr(t))
                if i % 5 == 4:
                    out.append(" ")
        return "".join(out)


class SimulatedEngine:
    def __init__(self, plan: Plan, factory: "SimulatedFactory"):
        self.plan = plan
        self._factory = factory
        self._aborted = threading.Event()
        self.closed = False

    def generate(self, prefix, limit, eos, on_step):
        sequence = list(prefix)
        produced = 0
        eos_id = min(eos) if eos else 0
        k = 3 if self.plan.drafter else 0
        while produced < limit:
            for stage in self.plan.stages:
                if self._aborted.is_set():
                    # Like the MLX engine: killing the workers makes every pipe
                    # end, so the error names every Mac, not just the hung one.
                    raise StageLost("aborted", tuple(sorted(self.plan.nodes
                                                            - {self.plan.stages[0].node})))
                if stage.node in self._factory.unplugged:
                    raise StageLost(f"stage {stage.node} disconnected", (stage.node,))
            if self._factory.step_s:
                self._factory.sleep(self._factory.step_s)
            want = 1 + k
            committed = []
            for _ in range(min(want, limit - produced)):
                token = next_token(sequence, WordTokenizer.vocab, eos_id)
                committed.append(token)
                sequence.append(token)
                produced += 1
                if token in eos:
                    break
            accepted = max(0, len(committed) - 1) if k else 0
            on_step(dict(proposed=k, accepted=accepted, verify_s=self._factory.step_s),
                    committed[:k] if k else [], committed, [])
            if committed[-1] in eos:
                return

    def abort(self):
        self._aborted.set()

    def close(self):
        self.closed = True


class SimulatedFactory:
    def __init__(self, spec: ModelSpec, *, step_s: float = 0.0, build_s: float = 0.0,
                 sleep=time.sleep):
        self.spec = spec
        self.step_s = step_s
        self.build_s = build_s
        self.sleep = sleep
        self.unplugged: set[str] = set()
        self.builds: list[Plan] = []

    def unplug(self, node_id: str) -> None:
        self.unplugged.add(node_id)

    def plug(self, node_id: str) -> None:
        self.unplugged.discard(node_id)

    def build(self, plan: Plan, previous=None) -> SimulatedEngine:
        if self.build_s:
            self.sleep(self.build_s)
        for stage in plan.stages:
            if stage.node in self.unplugged:
                raise StageLost(f"no se pudo cargar {stage.node}", (stage.node,))
        self.builds.append(plan)
        return SimulatedEngine(plan, self)

    def reachable(self, node: Node) -> bool:
        return node.id not in self.unplugged


def office_spec(name="qwen72-sim", *, layers=80, layer_gib=0.45, head_gib=1.5,
                drafter=True) -> ModelSpec:
    """Numbers shaped like Qwen2.5-72B at 4 bits: 80 layers of about 0.45 GiB."""
    return ModelSpec(name=name, layers=layers, layer_bytes=int(layer_gib * GiB),
                     head_bytes=int(head_gib * GiB), drafter_bytes=GiB if drafter else 0)


def fallback_spec(name="qwen32-sim") -> ModelSpec:
    """A smaller model of the same family (same tokenizer), for when the 72B can't fit."""
    return office_spec(name, layers=64, layer_gib=0.25, head_gib=1.0, drafter=False)
