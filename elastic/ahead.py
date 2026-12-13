"""One step of greedy lookahead. The verifier always has the last word."""
from time import perf_counter

import mlx.core as mx


def prepare_branches(model, ids, pos, candidates, k, eos, mode, remaining):
    return list(iter_branches(model, ids, pos, candidates, k, eos, mode, remaining))


def iter_branches(model, ids, pos, candidates, k, eos, mode, remaining):
    """Guess the correction at each cut, or the bonus after full acceptance."""
    stage = model.stages[0]
    stage.rewind(pos)
    x = stage.embed(mx.array([[*ids, *candidates]]))
    h = stage.forward(x, pos)
    logits = stage.logits(h[:, -len(candidates)-1:, :])
    # At a rejection the verifier must choose a different token. Take the
    # highest-scoring alternative to the original proposal at that position.
    best = mx.argmax(logits, axis=-1).tolist()
    if mode == "branches":
        excluded = mx.array([*candidates, -1])[:, None]
        masked = mx.where(mx.arange(logits.shape[-1])[None, :] == excluded, -mx.inf, logits)
        best = mx.argmax(masked, axis=-1).tolist()

    # Longest prefix first. Each shorter branch can trim the previous KV
    # suffix, so there is only one cache and no need to clone the model.
    cuts = range(len(candidates), -1, -1) if mode == "branches" else [len(candidates)]
    for cut in cuts:
        n = min(k, remaining - cut - 2)
        token = best[cut]
        if n <= 0 or token in eos or any(t in eos for t in candidates[:cut]):
            continue
        continuation = model.propose([token], pos + len(ids) + cut, n, eos)
        yield [[*candidates[:cut], token], continuation]


def span(events, lane, kind, start, end, compute=None):
    """Durations are measured. Center remote work in its observed round trip."""
    if events is None:
        return
    if compute is None:
        events.append([lane, kind, start, end])
        return
    margin = max(0, (end - start - compute) / 2)
    events.extend([[lane, "io", start, start + margin],
                   [lane, kind, start + margin, end - margin],
                   [lane, "io", end - margin, end]])


def request_branches(draft, request, events):
    start = perf_counter()
    branches, compute = draft.exchange(request)
    end = perf_counter()
    span(events, 3, "ahead", start, end, compute)
    return {tuple(prefix): tokens for prefix, tokens in branches}, end
