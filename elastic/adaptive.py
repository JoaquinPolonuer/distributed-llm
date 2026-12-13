"""Optional experiments on the dedicated Qwen drafter. The target stays fixed."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from queue import Empty, SimpleQueue
from time import perf_counter

from .ahead import iter_branches, span
from .speculative import verify


@dataclass(frozen=True)
class Policy:
    omit: int = -1
    repeat: int = -1
    k: int = 4
    branches: int = 5
    fraction: float = 0.8

    def __post_init__(self):
        if not (1 <= self.k <= 8 and 1 <= self.branches <= self.k+1
                and 0 < self.fraction <= 1):
            raise ValueError("Política inválida")


def layer_order(depth, omit, repeat):
    if omit == repeat == -1:
        return list(range(depth))
    if not (0 <= omit < depth-1 and 0 <= repeat < depth-1 and abs(omit-repeat) >= 2):
        raise ValueError("Los pares deben existir y no superponerse")
    result = []
    for i in range(depth):
        if i not in (omit, omit+1):
            result.append(i)
        if i == repeat+1:
            result.extend([repeat, repeat+1])
    return result


def serve_request(model, request, writer):
    """Route changes are only sent between requests, before prompt prefill."""
    from mlx_lm.models.cache import KVCache
    stage = model.stages[0]

    def reply(data):
        writer.write(json.dumps(data).encode() + b"\n")
        writer.flush()

    if request["op"] == "route":
        if not hasattr(model, "original_layers"):
            model.original_layers = list(stage.net.layers)
        order = layer_order(len(model.original_layers), *request["pair"])
        stage.net.layers = [model.original_layers[i] for i in order]
        # A repeated layer shares weights, but not KV state.
        stage.cache = [KVCache() for _ in order]
        reply(order)
        return
    if request["op"] != "stream":
        raise ValueError("Operación de draft desconocida")
    k, cap, budget = request["k"], request["cap"], request["budget_s"]
    if not (0 < len(request["candidates"]) <= k <= 8 and 1 <= cap <= k+1
            and 0 <= budget <= 60):
        raise ValueError("Presupuesto inválido")
    start = perf_counter()
    branches = iter_branches(model, request["ids"], request["pos"], request["candidates"],
                             k, request["eos"], "branches", request["remaining"])
    # First branch probes the current cost. Avoid starting work unlikely to finish.
    for count, branch in enumerate(islice(branches, cap), 1):
        reply(branch)
        elapsed = perf_counter() - start
        if elapsed * (1 + 1/count) >= budget:
            break
    reply({"compute_s": perf_counter() - start} if request.get("trace") else None)


def configure(draft, policy):
    return draft.exchange({"op": "route", "pair": [policy.omit, policy.repeat]})


def read_branches(draft, request, inbox):
    """Only one thread may use the draft pipe. Always drain through the sentinel."""
    start = perf_counter()
    process = draft.process
    process.stdin.write(json.dumps(request).encode()+b"\n")
    process.stdin.flush()
    count = 0
    while True:
        line = process.stdout.readline(16384)
        if not line:
            raise EOFError("Se desconectó el drafter")
        data = json.loads(line)
        if data is None or isinstance(data, dict):
            return count, start, perf_counter(), data["compute_s"] if data else None
        prefix, tokens = data
        inbox.put((prefix, tokens, perf_counter()))
        count += 1


def adaptive_decode(target, draft, prompt, eos, limit, policy, *, trace=False, on_step=None):
    """Use the resident draft route. Late guesses cannot change the confirmed prefix.

    Only use branches from the current request. If a previous draft is still
    computing, keep verifying cached tokens or take a greedy step, then replay
    from the last safe draft position once the pipe is available.
    """
    if not prompt or limit < 1:
        raise ValueError("Prompt vacío o límite inválido")
    start = perf_counter()
    first = target.forward(prompt, 0)[0]
    first_s = perf_counter()-start
    if on_step:
        on_step(dict(phase="prefill", verify_s=first_s), [], [first], [])
    seq = [*prompt, first]
    cursor = len(prompt)
    if first not in eos and limit > 1:
        draft.propose(prompt, 0, 0, eos)
    ready = perf_counter()
    pending = None
    cached = []
    verify_estimate = None
    total_branches = 0
    steps = []
    events = [] if trace else None
    reported = 0

    def finish(future):
        count, begin, end, compute = future.result()
        span(events, 3, "ahead", begin, end, compute)
        return count

    with ThreadPoolExecutor(1) as executor:
        while len(seq)-len(prompt) < limit and seq[-1] not in eos:
            before = perf_counter()
            if pending is not None and pending.done():
                total_branches += finish(pending)
                pending = None
            base = len(seq)-1
            left = limit - (len(seq)-len(prompt))
            n = min(policy.k, left-1)
            candidates = cached[:n]
            hit = bool(candidates)
            cached = []
            if n and not candidates and pending is None:
                candidates = draft.propose(seq[cursor:], cursor, n, eos)
                span(events, 3, "draft", before, perf_counter(), draft.compute_s)
                if not 0 < len(candidates) <= n:
                    raise ValueError("Propuestas inválidas")
            inbox = None
            if candidates and pending is None and left > 2:
                inbox = SimpleQueue()
                budget = min(60, (verify_estimate or 0) * policy.fraction)
                request = dict(op="stream", pos=cursor, ids=seq[cursor:], candidates=candidates,
                               k=policy.k, cap=policy.branches, eos=sorted(eos),
                               remaining=left, budget_s=budget, trace=trace)
                pending = executor.submit(read_branches, draft, request, inbox)
                # iter_branches consumes at least the full committed prefix.
                cursor = base + 1
            verify_start = perf_counter()
            scores = target.forward([seq[-1], *candidates], base, block=bool(candidates),
                                    events=events)
            committed, accepted = verify(candidates, scores, eos)
            seq.extend(committed)
            verified = perf_counter()
            duration = verified - verify_start
            if candidates:
                verify_estimate = (duration if verify_estimate is None
                                   else .7*verify_estimate + .3*duration)
            if inbox is not None:
                while True:
                    try:
                        prefix, tokens, arrived = inbox.get_nowait()
                    except Empty:
                        break
                    if prefix == committed and arrived <= verified:
                        cached = tokens
            finished = len(seq)-len(prompt) == limit or seq[-1] in eos
            if finished and pending is not None:
                total_branches += finish(pending)
                pending = None
            steps.append(dict(proposed=len(candidates), accepted=accepted, hit=hit,
                              ready=bool(cached), wait_s=0.0,
                              emitted=len(committed), fallback=bool(n and not candidates),
                              draft_s=verify_start-before, verify_s=duration))
            if on_step:
                fresh = events[reported:] if trace else []
                reported += len(fresh)
                on_step(steps[-1], candidates, committed, fresh)
    end = perf_counter()
    timeline = {} if not trace else dict(events=[
        [lane, kind, a-ready, b-ready] for lane, kind, a, b in sorted(events, key=lambda e: e[2])])
    return dict(ids=seq[len(prompt):], steps=steps, first_s=first_s,
                total_s=end-start, decode_s=end-ready, drain_s=end-verified if steps else 0.0,
                branches=total_branches, **timeline)
