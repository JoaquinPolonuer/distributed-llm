"""Greedy block verification for dense Qwen models, with one logical drafter."""
import json
from time import perf_counter

import mlx.core as mx

from .wire import CHUNK


class Pipeline:
    """One ordered KV cache per layer. Each request replaces the suffix at pos."""

    def __init__(self, stages):
        self.stages = stages
        self.transport_s = 0.0
        if stages[0].args.model_type not in ("qwen2", "qwen3"):
            raise ValueError("La verificación por bloques requiere Qwen denso")

    def forward(self, ids, pos, block=False):
        first = self.stages[0]
        if not ids or (block and len(ids) > CHUNK):
            raise ValueError("Longitud de bloque inválida")
        first.rewind(pos)
        for i in range(0, len(ids), CHUNK):
            chunk = ids[i:i+CHUNK]
            x = first.forward(first.embed(mx.array([chunk])), pos)
            for remote in self.stages[1:]:
                start = perf_counter()
                x = remote.forward(x, pos, block=block)
                # Includes SSH, serialization and scheduling on both machines.
                self.transport_s += perf_counter() - start - remote.compute_ns / 1e9
            pos += len(chunk)
        if block:
            return first.predict_block(x)
        return [first.predict(x)]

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
        pos, ids, n, eos = json.loads(line)
        if not 0 <= n < CHUNK or not 0 < len(ids) <= stage.args.max_position_embeddings:
            raise ValueError("Pedido de draft inválido")
        start = perf_counter()
        result = model.propose(ids, pos, n, eos)
        writer.write(json.dumps([result, perf_counter()-start]).encode() + b"\n")
        writer.flush()


class Dedicated:
    def __init__(self, worker):
        self.process = worker.process
        self.transport_s = 0.0

    def propose(self, ids, pos, n, eos):
        start = perf_counter()
        request = json.dumps([pos, ids, n, sorted(eos)]).encode()
        self.process.stdin.write(request + b"\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline(16384)
        if not reply:
            raise EOFError("Se desconectó el drafter")
        tokens, compute = json.loads(reply)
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


def decode(target, draft, prompt, eos, limit, k):
    """k=0 is the same pipeline with greedy single-token decoding."""
    if not prompt or limit < 1 or not 0 <= k < CHUNK or (k and draft is None):
        raise ValueError("Parámetros de generación inválidos")
    start = perf_counter()
    first = target.forward(prompt, 0)[0]
    target_ready = perf_counter()
    if k and first not in eos and limit > 1:
        draft.propose(prompt, 0, 0, eos)
    ready = perf_counter()
    seq = [*prompt, first]
    draft_pos = len(prompt)
    steps = []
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
        if n:
            candidates = draft.propose(seq[draft_pos:], draft_pos, n, eos)
            if not 0 < len(candidates) <= n:
                raise ValueError("Cantidad de propuestas inválida")
        proposed = perf_counter()
        predictions = target.forward([seq[-1], *candidates], base, block=bool(candidates))
        committed, accepted = verify(candidates, predictions, eos)
        seq.extend(committed)
        # On rejection the next forward trims excess KV entries across all
        # shards. On full acceptance the draft must replay the last match.
        draft_pos = min(len(seq) - 1, base + len(candidates))
        steps.append(dict(proposed=len(candidates), accepted=accepted,
                          draft_transport_s=draft.transport_s-draft_transport if n else 0,
                          target_transport_s=target.transport_s-target_transport,
                          emitted=len(committed), draft_s=proposed-before if n else 0,
                          verify_s=perf_counter()-proposed))
    end = perf_counter()
    return dict(ids=seq[len(prompt):], first_s=target_ready-start,
                draft_prefill_s=ready-target_ready if k else 0, decode_s=end-ready,
                total_s=end-start, steps=steps)
