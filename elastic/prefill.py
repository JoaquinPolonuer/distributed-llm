"""Measure the target prefill independently from the decode-only benchmark."""
from time import perf_counter


def run_prefill(target, prompt, *, trace, on_step):
    """Trace only when observed. Prefill spans use the same absolute clock as decode."""
    spans = [] if trace and on_step is not None else None
    start = perf_counter()
    if spans is None:
        first = target.forward(prompt, 0)[0]
    else:
        first = target.forward(prompt, 0, events=spans)[0]
    ready = perf_counter()
    if on_step is not None:
        reused = getattr(target, "reused_prefix_tokens", 0)
        on_step(dict(phase="prefill", verify_s=ready-start, reused_prefix_tokens=reused,
                     prefill_tokens=len(prompt)-reused), [], [first], spans or [])
    return first, start, ready
