"""Decide which Mac holds which contiguous layer range, and who drafts.

Pure functions over `Node` snapshots, so every decision is unit tested.

Rules, in order:

1. The coordinator (the gateway Mac) is always stage 0: it holds the
   embedding and the LM head and picks each token.
2. Stability: if every stage of the previous plan may still hold layers
   (offer "full"; ALIVE, or SUSPECT after a short heartbeat gap), keep it.
   Moving layers costs a reload.
3. Minimal repair: if stages were lost, survivors keep their ranges and each
   lost range goes to the best unused Mac, preferring the one that was
   drafting (it is idle once speculation stops). If that Mac is a few layers
   short, the stage before it absorbs them. Only the Macs whose range changed
   load weights, which is what makes failover fast.
4. Otherwise re-plan from scratch: the fewest Macs whose capacity covers the
   model, with ranges proportional to capacity (Parallax-style water-filling).
5. A drafter is any remaining Mac with room for it. Macs whose owner is
   working ("light" offer) may draft but never hold layers.

`None` means the model does not fit on what is alive: the caller falls back
to a smaller model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .membership import Node, holds_layers


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    layer_bytes: int
    head_bytes: int = 0  # embedding + LM head, on stage 0
    drafter_bytes: int = 0  # 0 = this model runs without a drafter
    headroom: float = 0.15  # KV cache, activations and the OS

    def __post_init__(self):
        if self.layers < 1 or self.layer_bytes < 1 or not 0 <= self.headroom < 1:
            raise ValueError("Especificación de modelo inválida")


@dataclass(frozen=True)
class Stage:
    node: str
    host: str
    start: int
    stop: int  # exclusive

    @property
    def size(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class Plan:
    model: str
    stages: tuple[Stage, ...]
    drafter: str | None = None
    drafter_host: str | None = None
    generation: int = 0
    reason: str = "initial"
    moved: tuple[str, ...] = field(default=(), compare=False)  # nodes that must load weights

    @property
    def sizes(self) -> list[int]:
        return [s.size for s in self.stages]

    @property
    def nodes(self) -> set[str]:
        nodes = {s.node for s in self.stages}
        if self.drafter:
            nodes.add(self.drafter)
        return nodes

    def describe(self) -> str:
        parts = [f"{s.node}:{s.start}-{s.stop - 1}" for s in self.stages]
        if self.drafter:
            parts.append(f"drafter:{self.drafter}")
        return " ".join(parts)


def capacity(node: Node, spec: ModelSpec, *, first: bool = False) -> int:
    """How many layers this Mac can hold right now."""
    usable = node.memory_bytes * (1 - spec.headroom) - (spec.head_bytes if first else 0)
    return max(0, int(usable // spec.layer_bytes))


def place(spec: ModelSpec, nodes: list[Node], coordinator: str,
          previous: Plan | None = None) -> Plan | None:
    by_id = {n.id: n for n in nodes if n.schedulable}
    # Macs that may keep the range they hold (a superset of the ones that may take one).
    keep = {n.id: n for n in nodes if holds_layers(n)}
    if coordinator not in by_id:
        return None
    generation = previous.generation + 1 if previous else 0
    if previous is not None and previous.model == spec.name:
        if all(s.node in keep for s in previous.stages):
            plan = _with_drafter(previous, spec, by_id, previous.drafter)
            if plan.drafter == previous.drafter:
                return previous
            return _replace(plan, generation, "drafter changed", ())
        repaired = _repair(spec, by_id, keep, previous, generation)
        if repaired is not None:
            return repaired
    return _fresh(spec, by_id, coordinator, generation, previous)


def _repair(spec, by_id, keep, previous, generation):
    """Survivors keep their ranges. A lost range goes to the best unused Mac;
    if that Mac is a little short, the stage before it absorbs the rest."""
    used = {s.node for s in previous.stages if s.node in keep}
    stages: list[Stage] = []
    moved: list[str] = []
    for stage in previous.stages:
        if stage.node in keep:
            stages.append(stage)
            continue
        candidates = [n for n in by_id.values() if n.id not in used and n.offer == "full"]
        if not candidates:
            return None
        # The idle drafter first, then the roomiest Mac.
        best = max(candidates, key=lambda n: (n.id == previous.drafter, n.memory_bytes, n.id))
        room = capacity(best, spec)
        deficit = stage.size - room
        start = stage.start
        if deficit > 0:
            if not stages or room < 1:
                return None
            left = stages[-1]
            node = keep[left.node]
            if capacity(node, spec, first=left.start == 0) - left.size < deficit:
                return None
            stages[-1] = Stage(left.node, left.host, left.start, left.stop + deficit)
            moved.append(left.node)
            start += deficit
        used.add(best.id)
        moved.append(best.id)
        stages.append(Stage(best.id, best.host, start, stage.stop))
    lost = [s.node for s in previous.stages if s.node not in keep]
    plan = Plan(spec.name, tuple(stages), generation=generation,
                reason="repair: " + ", ".join(lost), moved=tuple(dict.fromkeys(moved)))
    return _with_drafter(plan, spec, by_id, previous.drafter)


def _fresh(spec, by_id, coordinator, generation, previous):
    first = by_id[coordinator]
    others = sorted((n for n in by_id.values() if n.id != coordinator and n.offer == "full"),
                    key=lambda n: (-n.memory_bytes, n.id))
    chosen = [first]
    caps = [capacity(first, spec, first=True)]
    for node in others:
        if sum(caps) >= spec.layers:
            break
        cap = capacity(node, spec)
        if cap > 0:
            chosen.append(node)
            caps.append(cap)
    if sum(caps) < spec.layers or caps[0] < 1:
        return None
    sizes = _water_fill(spec.layers, caps)
    stages, start = [], 0
    for node, size in zip(chosen, sizes):
        if size:
            stages.append(Stage(node.id, node.host, start, start + size))
            start += size
    old = {(s.node, s.start, s.stop) for s in previous.stages} if previous else set()
    moved = tuple(s.node for s in stages if (s.node, s.start, s.stop) not in old)
    plan = Plan(spec.name, tuple(stages), generation=generation,
                reason="replan" if previous else "initial", moved=moved)
    return _with_drafter(plan, spec, by_id, previous.drafter if previous else None)


def _water_fill(total: int, caps: list[int]) -> list[int]:
    """Integer sizes proportional to `caps`, none above its cap, summing to `total`."""
    sizes = [0] * len(caps)
    open_ = set(range(len(caps)))
    remaining = total
    while remaining and open_:
        weight = sum(caps[i] for i in open_)
        share = {i: caps[i] * remaining / weight for i in open_}
        progressed = False
        for i in sorted(open_, key=lambda i: -share[i]):
            add = min(caps[i] - sizes[i], max(1, int(share[i])), remaining)
            if add > 0:
                sizes[i] += add
                remaining -= add
                progressed = True
            if sizes[i] >= caps[i]:
                open_.discard(i)
            if not remaining:
                break
        if not progressed:
            break
    return sizes


def _with_drafter(plan: Plan, spec: ModelSpec, by_id: dict, preferred: str | None) -> Plan:
    if not spec.drafter_bytes:
        return _replace(plan, plan.generation, plan.reason, plan.moved, drafter=None)
    used = {s.node for s in plan.stages}
    budget = spec.drafter_bytes / (1 - spec.headroom)
    candidates = [n for n in by_id.values() if n.id not in used and n.memory_bytes >= budget]
    if not candidates:
        return _replace(plan, plan.generation, plan.reason, plan.moved, drafter=None)
    best = max(candidates, key=lambda n: (n.id == preferred, n.offer == "full",
                                          n.memory_bytes, n.id))
    return _replace(plan, plan.generation, plan.reason, plan.moved, drafter=best)


def _replace(plan: Plan, generation, reason, moved, drafter=...):
    if drafter is ...:
        name, host = plan.drafter, plan.drafter_host
    elif drafter is None:
        name, host = None, None
    else:
        name, host = drafter.id, drafter.host
    return Plan(plan.model, plan.stages, name, host, generation, reason, tuple(moved))
