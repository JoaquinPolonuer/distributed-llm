"""Live JSONL events for the stage dashboard.

The inference code only writes this file. The dashboard (top-level package
`dashboard/`) only reads it, so neither imports the other. Stdlib only: this
module is synced to every Mac with the rest of `elastic/`.

Each line is one JSON object with `v` (schema version), `t` (Unix seconds)
and `type`. Event types and fields are documented in dashboard/README.md.
"""
import json
import threading
import time
from pathlib import Path
from time import perf_counter

SCHEMA = 1
ROLES = ("coordinator", "target", "drafter", "standby")
# suspect: heartbeats stopped, may come back. draining: the owner is back,
# the Mac finishes the current answer and takes nothing new.
STATUSES = ("joining", "up", "down", "suspect", "draining")


class EventLog:
    """Thread-safe, line-buffered JSONL appender shared by every producer.

    `elastic.live` (through `Telemetry`) and `elastic.meter` may append to the
    same file from different processes. The file is opened in append mode and
    each event is one short line written at once, so lines don't interleave.
    """

    def __init__(self, path, *, clock=time.time):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", buffering=1, encoding="utf-8")
        self._lock = threading.Lock()
        self.clock = clock

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if not self._file.closed:
                self._file.close()

    def emit(self, kind, **fields):
        line = json.dumps(dict(v=SCHEMA, t=round(self.clock(), 6), type=kind, **fields),
                          ensure_ascii=False)
        with self._lock:
            if not self._file.closed:
                self._file.write(line + "\n")


class Telemetry:
    """Events of one `elastic.live` run. One instance per run.

    `detokenize` turns one token id into display text (tokenizer.decode([id])).
    `decode`, if given, decodes a whole id list. Committed text is then taken
    from the growing answer, so characters split across byte-level tokens
    (accents, ¿, emoji) show correctly instead of as U+FFFD.
    `lanes` maps the activity lanes used by `elastic.ahead.span` to node ids.
    Each instance starts a `session`, which clears the dashboard, so runs can
    be appended to the same file.
    """

    def __init__(self, path, detokenize=str, lanes=(), *, decode=None, clock=time.time,
                 perf=perf_counter):
        self._log = EventLog(path, clock=clock)
        # perf_counter() timestamps from decode traces map to wall clock.
        self._offset = clock() - perf()
        self._detokenize = detokenize
        self._lanes = dict(enumerate(lanes))
        self._request = 0
        self._decode = decode
        self._ids, self._text = [], ""
        self.emit("session")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._log.close()

    def emit(self, kind, **fields):
        self._log.emit(kind, **fields)

    def set_lanes(self, lanes):
        """Activity lane index -> node id, when a re-plan moves layers between Macs."""
        self._lanes = dict(lanes.items()) if isinstance(lanes, dict) else dict(enumerate(lanes))

    def node(self, node, status, *, role, label=None, layers=None, ram_gb=None):
        """A Mac joins (`joining` while it loads, then `up`) or leaves (`down`)."""
        if status not in STATUSES or role not in ROLES:
            raise ValueError(f"Estado o rol inválido: {status!r} {role!r}")
        self.emit("node", node=node, status=status, role=role, label=label or node,
                  layers=list(layers) if layers is not None else None, ram_gb=ram_gb)

    def request_start(self, *, prompt=None, k=0, mode="serial", model=None, prompt_tokens=None,
                      team=None):
        """`team` is who asked. The dashboard charges the answer's credits to it."""
        self._request += 1
        self.emit("request_start", request=self._request, prompt=prompt, k=k, mode=mode,
                  model=model, prompt_tokens=prompt_tokens, team=team)
        return self._request

    def request_end(self, result):
        tokens = len(result["ids"])
        decode_s = result["decode_s"]
        self.emit("request_end", request=self._request, tokens=tokens,
                  decode_s=round(decode_s, 6), total_s=round(result["total_s"], 6),
                  tps=round((tokens - 1) / decode_s, 4) if tokens > 1 and decode_s > 0 else None)

    def on_step(self, step, candidates, committed, events):
        """Observer for `speculative.decode(on_step=...)`.

        `committed[:step["accepted"]]` equals the accepted prefix of
        `candidates`. Any further committed token is the verifier's own
        correction or bonus token.
        """
        accepted = step.get("accepted", 0)
        prefill = {}
        if step.get("phase") == "prefill":
            self._ids, self._text = [], ""
            prefill = {k: step[k] for k in ("reused_prefix_tokens", "prefill_tokens") if k in step}
        activity = [dict(node=self._lanes.get(lane, f"lane{lane}"), kind=kind,
                         start=round(a + self._offset, 6), end=round(b + self._offset, 6))
                    for lane, kind, a, b in events]
        self.emit("step", request=self._request, phase=step.get("phase", "decode"),
                  draft=[self._detokenize(t) for t in candidates],
                  accepted=accepted,
                  committed=[self._piece(t) for t in committed],
                  prefetched=bool(step.get("hit")),
                  draft_s=round(step.get("draft_s", 0), 6),
                  verify_s=round(step.get("verify_s", 0), 6),
                  activity=activity, **prefill)

    def _piece(self, token):
        """Text this committed token adds to the answer. One string per token."""
        if self._decode is None:
            return self._detokenize(token)
        self._ids.append(token)
        text = self._decode(self._ids)
        if text.endswith("\ufffd"):
            return ""  # incomplete UTF-8: the next token completes it
        piece, self._text = text[len(self._text):], text
        return piece
