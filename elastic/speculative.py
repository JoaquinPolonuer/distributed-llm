"""Greedy block verification for dense Qwen models, with one logical drafter."""
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter

import mlx.core as mx

from .ahead import prepare_branches, request_branches, span
from .prefill import run_prefill
from .wire import CHUNK


class Pipeline:
    """One ordered KV cache per layer. Each request replaces the suffix at pos."""

    def __init__(self, stages):
        self.stages = stages
        self.transport_s = 0.0
        self.set_public_prefix(())
        if stages[0].args.model_type not in ("qwen2", "qwen3"):
            raise ValueError("La verificación por bloques requiere Qwen denso")

    def set_public_prefix(self, ids):
        """Only configure with a public, tokenizer-derived header. Empty disables reuse."""
        self._public_prefix = tuple(ids)
        self.invalidate_prefix()

    def invalidate_prefix(self):
        """Call after external changes to a stage's weights or KV state."""
        self._primed_stages = None
        self.reused_prefix_tokens = 0

    def prime_public_prefix(self):
        """Optionally fill the header once during startup, before accepting requests."""
        self.invalidate_prefix()
        if self._public_prefix:
            self._forward(list(self._public_prefix), 0, False, None)
            self._primed_stages = tuple(self.stages)

    def forward(self, ids, pos, block=False, *, events=None):
        n = len(self._public_prefix)
        if not n:
            return self._forward(ids, pos, block, events)
        # Only row zero of a fresh prompt may skip work. Never skip any
        # verification rows, even if the tokens happen to match the header.
        matches = (pos == 0 and not block and len(ids) > n
                   and tuple(ids[:n]) == self._public_prefix)
        if pos < n:
            hit = (matches and self._primed_stages is not None
                   and len(self.stages) == len(self._primed_stages)
                   and all(old is new for old, new in zip(self._primed_stages, self.stages)))
            self.invalidate_prefix()
            if hit:
                # All stages rewind to n. No previous private suffix is read.
                ids, pos = ids[n:], n
                self.reused_prefix_tokens = n
        try:
            result = self._forward(ids, pos, block, events)
        except BaseException:
            self.invalidate_prefix()
            raise
        if matches:
            self._primed_stages = tuple(self.stages)
        return result

    def _forward(self, ids, pos, block, events):
        first = self.stages[0]
        if not ids or (block and len(ids) > CHUNK):
            raise ValueError("Longitud de bloque inválida")
        first.rewind(pos)
        for i in range(0, len(ids), CHUNK):
            chunk = ids[i:i+CHUNK]
            start = perf_counter()
            x = first.forward(first.embed(mx.array([chunk])), pos)
            span(events, 0, "target", start, perf_counter())
            for lane, remote in enumerate(self.stages[1:], 1):
                start = perf_counter()
                x = remote.forward(x, pos, block=block)
                # Includes SSH, serialization and scheduling on both machines.
                end = perf_counter()
                self.transport_s += end - start - remote.compute_ns / 1e9
                span(events, lane, "target", start, end, remote.compute_ns / 1e9)
            pos += len(chunk)
        start = perf_counter()
        result = first.predict_block(x) if block else [first.predict(x)]
        span(events, 0, "target", start, perf_counter())
        return result

    def propose(self, ids, pos, n, eos):
        # n=0 primes only the prompt. Otherwise the last proposal is not
        # processed until the next round, if the verifier accepts it.
        prediction = self.forward(ids, pos)[0]
        proposed = []
        for i in range(n):
            if i:
                prediction = self.forward([prediction], pos + len(ids) + i - 1)[0]
            proposed.append(prediction)
            if prediction in eos:
                break
        return proposed


def serve_draft(stage, reader, writer):
    """Run the entire autoregressive proposal loop on the dedicated Mac."""
    model = Pipeline([stage])
    for line in reader:
        request = json.loads(line)
        if isinstance(request, dict):
            from .adaptive import serve_request
            serve_request(model, request, writer)
            continue
        pos, ids, n, eos, *ahead = request
        if not 0 <= n < CHUNK or not 0 < len(ids) <= stage.args.max_position_embeddings:
            raise ValueError("Pedido de draft inválido")
        start = perf_counter()
        if ahead:
            candidates, mode, remaining = ahead
            if mode not in ("one", "branches") or not 0 < len(candidates) <= n <= 8:
                raise ValueError("Ramas inválidas")
            result = prepare_branches(model, ids, pos, candidates, n, eos, mode, remaining)
        else:
            result = model.propose(ids, pos, n, eos)
        writer.write(json.dumps([result, perf_counter()-start]).encode() + b"\n")
        writer.flush()


class Dedicated:
    def __init__(self, worker):
        self.process = worker.process
        self.transport_s = 0.0

    def exchange(self, payload):
        request = json.dumps(payload).encode()
        self.process.stdin.write(request + b"\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline(16384)
        if not reply:
            raise EOFError("Se desconectó el drafter")
        return json.loads(reply)

    def propose(self, ids, pos, n, eos):
        start = perf_counter()
        tokens, compute = self.exchange([pos, ids, n, sorted(eos)])
        self.compute_s = compute
        self.transport_s += perf_counter() - start - compute
        return tokens


def verify(candidates, predictions, eos):
    """Row i predicts candidate i. Row K predicts the bonus after K matches."""
    if len(predictions) != len(candidates) + 1:
        raise ValueError("Falta una predicción del verificador")
    for i, token in enumerate(candidates):
        if token != predictions[i]:
            return predictions[:i+1], i
        if token in eos:
            return predictions[:i+1], i+1
    return predictions, len(candidates)


def decode(target, draft, prompt, eos, limit, k, *, mode="serial", trace=False, on_step=None):
    """k=0 is the same pipeline with greedy single-token decoding.

    `on_step(step, candidates, committed, events)` is called after the first
    token and after every verification, on the calling thread. `events` holds
    only the new activity intervals (perf_counter seconds), or [] without
    `trace`. Prefill intervals are sent only to the observer. The result
    timeline still starts at decode and contains no prefill intervals.
    The observer must not change any argument.
    """
    if not prompt or limit < 1 or not 0 <= k < CHUNK or (k and draft is None):
        raise ValueError("Parámetros de generación inválidos")
    if mode not in ("serial", "one", "branches", "adaptive"):
        raise ValueError("Modo de especulación desconocido")
    if mode != "serial" and (not isinstance(draft, Dedicated) or not 1 <= k <= 8):
        raise ValueError("Las ramas requieren drafter dedicado y K entre 1 y 8")
    if mode == "adaptive":
        from .adaptive import Policy, adaptive_decode
        policy = Policy(k=k, branches=min(k + 1, 5))
        return adaptive_decode(target, draft, prompt, eos, limit, policy,
                               trace=trace, on_step=on_step)
    # Only the blocking SSH exchange runs in the background. The 72B stays
    # on its original thread, and each remote model has a single owner.
    with (ThreadPoolExecutor(1) if mode != "serial" else nullcontext()) as pool:
        return _decode(target, draft, prompt, eos, limit, k, mode, trace, pool, on_step)


def _decode(target, draft, prompt, eos, limit, k, mode, trace, pool, on_step=None):
    first, start, target_ready = run_prefill(target, prompt, trace=trace, on_step=on_step)
    if k and first not in eos and limit > 1:
        draft.propose(prompt, 0, 0, eos)
    ready = perf_counter()
    seq = [*prompt, first]
    draft_pos = len(prompt)
    steps = []
    cached = None
    events = [] if trace else None
    reported = 0
    while len(seq) - len(prompt) < limit and seq[-1] not in eos:
        # Both caches retain only the committed prefix. The last committed
        # token anchors row zero of the target's next forward pass.
        base = len(seq) - 1
        remaining = limit - (len(seq) - len(prompt))
        n = min(k, remaining - 1)
        draft_transport = draft.transport_s if n else 0
        target_transport = target.transport_s
        before = perf_counter()
        candidates = []
        hit = bool(n and cached)
        if hit:
            candidates = cached[:n]
        elif n:
            candidates = draft.propose(seq[draft_pos:], draft_pos, n, eos)
            if isinstance(draft, Dedicated):
                span(events, 3, "draft", before, perf_counter(), draft.compute_s)
            if not 0 < len(candidates) <= n:
                raise ValueError("Cantidad de propuestas inválida")
        proposed = perf_counter()
        future = None
        if pool and candidates and remaining > 2:
            request = [draft_pos, seq[draft_pos:], k, sorted(eos), candidates, mode, remaining]
            future = pool.submit(request_branches, draft, request, events)
        predictions = target.forward([seq[-1], *candidates], base, block=bool(candidates),
                                     events=events)
        committed, accepted = verify(candidates, predictions, eos)
        verified = perf_counter()
        seq.extend(committed)
        cached = None
        branches = {}
        arrived = None
        if future:
            branches, arrived = future.result()
            # Exact prefix including the verifier's correction/bonus. The
            # next request replays committed tokens over the scratch suffix.
            cached = branches.get(tuple(committed))
            draft_pos = base + 1
        elif not hit:
            draft_pos = min(len(seq) - 1, base + len(candidates))
        steps.append(dict(proposed=len(candidates), accepted=accepted,
                          hit=hit, branches=len(branches), matched=bool(cached),
                          ready=bool(cached and arrived <= verified),
                          wait_s=max(0, arrived-verified) if arrived else 0,
                          start_s=before-ready, verified_s=verified-ready,
                          draft_transport_s=draft.transport_s-draft_transport if n else 0,
                          target_transport_s=target.transport_s-target_transport,
                          emitted=len(committed), draft_s=proposed-before if n else 0,
                          verify_s=verified-proposed))
        if on_step:
            fresh = events[reported:] if events is not None else []
            reported += len(fresh)
            on_step(steps[-1], candidates, committed, fresh)
    end = perf_counter()
    timeline = {} if events is None else dict(events=[
        [lane, kind, a-ready, b-ready] for lane, kind, a, b in sorted(events, key=lambda e: e[2])])
    return dict(ids=seq[len(prompt):], first_s=target_ready-start,
                draft_prefill_s=ready-target_ready if k else 0, decode_s=end-ready,
                total_s=end-start, steps=steps, **timeline)
