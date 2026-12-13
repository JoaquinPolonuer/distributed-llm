"""Fold telemetry events into what the stage screen shows.

`Dashboard` is a plain reducer: `apply(event)` mutates it and `snapshot(now)`
returns a JSON-ready dict. It never reads the clock or touches I/O, so it is
deterministic under test and the server owns all threading.
"""
from collections import deque
from dataclasses import asdict, dataclass

from .receipt import ReceiptBook

# Committed tokens are bucketed per second. The hero number and the chart
# average over this many seconds so one large accepted batch doesn't spike.
RATE_WINDOW_S = 3


@dataclass
class Node:
    id: str
    label: str
    role: str
    status: str
    layers: list | None
    since: float


class Dashboard:
    def __init__(self, *, baseline_tps=None, history_s=90, activity_s=12,
                 max_tokens=400, log_size=12, receipts=None):
        self.baseline_tps = baseline_tps
        # Receipts are their own reducer fed from here, so pricing and
        # energy rules stay out of the stage view.
        self.receipts = receipts if receipts is not None else ReceiptBook()
        self.history_s = history_s
        self.activity_s = activity_s
        self.max_tokens = max_tokens
        self.log_size = log_size
        self.invalid = 0
        self.last_event_t = None
        self._reset()

    def _reset(self):
        """Forget everything about earlier runs. Health counters survive."""
        self.nodes = {}
        self.log = deque(maxlen=self.log_size)
        self.bins = {}
        self.activity = deque()
        self.request = None
        self.steps = deque()
        self.shown_tokens = 0
        self.decode_from = None
        self.drafted = 0
        self.accepted = 0
        self.verifications = 0
        self.committed = 0
        self.prefetched = 0
        self.completed = 0
        self.last_tps = None
        self.plan = None
        self.failovers = deque(maxlen=self.log_size)
        self.fleet = {}
        self.receipts.reset()

    # -- reducer -----------------------------------------------------------

    def apply(self, event):
        handler = getattr(self, "_on_" + event["type"])
        handler(event)
        t = event["t"]
        self.last_event_t = t if self.last_event_t is None else max(self.last_event_t, t)

    def reject(self):
        """Count a malformed line so the screen can show the feed is unhealthy."""
        self.invalid += 1

    def _on_session(self, e):
        # A new elastic.live run, possibly appended to the same file.
        self._reset()

    def _on_node(self, e):
        old = self.nodes.get(e["node"])
        layers = e.get("layers")
        if layers is None and old is not None and old.role == e["role"]:
            layers = old.layers
        if old is None or old.status != e["status"]:
            self.log.append(dict(t=e["t"], node=e["node"],
                                 label=e.get("label") or e["node"], status=e["status"]))
        since = old.since if old is not None and old.status == e["status"] else e["t"]
        self.nodes[e["node"]] = Node(e["node"], e.get("label") or e["node"], e["role"],
                                     e["status"], layers, since)

    def _on_request_start(self, e):
        self.request = dict(id=e["request"], prompt=e.get("prompt"), k=e.get("k", 0),
                            mode=e.get("mode"), model=e.get("model"), team=e.get("team"),
                            started=e["t"], done=False, tps=None, tokens=0)
        self.receipts.start(e, self.nodes)
        self.steps.clear()
        self.shown_tokens = 0
        self.decode_from = None

    def _on_step(self, e):
        if self.request is None or self.request["id"] != e["request"]:
            # Joined mid-request: show it anyway, without the prompt.
            self._on_request_start(dict(request=e["request"], t=e["t"]))
        draft, accepted, committed = e["draft"], e["accepted"], e["committed"]
        if e.get("phase") == "prefill":
            self.decode_from = e["t"]
        else:
            if self.decode_from is None:
                self.decode_from = e["t"]
            second = int(e["t"])
            self.bins[second] = self.bins.get(second, 0) + len(committed)
            self.verifications += 1
            self.committed += len(committed)
            self.drafted += len(draft)
            self.accepted += accepted
            self.prefetched += bool(e.get("prefetched"))
        extra = committed[accepted:]
        kind = "target" if not draft else ("bonus" if accepted == len(draft) else "correction")
        step = dict(t=e["t"], prefetched=bool(e.get("prefetched")),
                    # Accepted tokens show the committed text: the producer may
                    # detokenize the committed sequence better than lone drafts.
                    tokens=[dict(text=x, state="accepted") for x in committed[:accepted]]
                    + [dict(text=x, state="rejected") for x in draft[accepted:]]
                    + [dict(text=x, state=kind) for x in extra])
        self.steps.append(step)
        self.shown_tokens += len(step["tokens"])
        while self.shown_tokens > self.max_tokens and len(self.steps) > 1:
            self.shown_tokens -= len(self.steps.popleft()["tokens"])
        self.request["tokens"] += len(committed)
        self.receipts.step(e)
        for a in e.get("activity", ()):
            if a["end"] >= a["start"]:
                self.activity.append(dict(node=a["node"], kind=a["kind"],
                                          start=a["start"], end=a["end"]))

    def _on_request_end(self, e):
        self.receipts.finish(e, self.nodes)
        if self.request is not None and self.request["id"] == e["request"]:
            self.request["done"] = True
            self.request["tps"] = e.get("tps")
        self.completed += 1
        if e.get("tps") is not None:
            self.last_tps = e["tps"]

    def _on_plan(self, e):
        self.plan = dict(model=e.get("model"), generation=e.get("generation"),
                         reason=e.get("reason"), drafter=e.get("drafter"), t=e["t"])

    def _on_failover(self, e):
        """An answer survived a Mac leaving. Shown as a banner and in the log."""
        self.failovers.append(dict(t=e["t"], at_token=e["at_token"], lost=e["lost"],
                                   gap_s=e.get("gap_s"), plan=e.get("plan"),
                                   model=e.get("model")))
        self.log.append(dict(t=e["t"], node=",".join(e["lost"]), kind="failover",
                             label=", ".join(self._label(n) for n in e["lost"]),
                             status="failover", gap_s=e.get("gap_s"),
                             at_token=e["at_token"]))

    def _on_fleet(self, e):
        self.fleet[e["node"]] = dict(state=e["state"], offer=e.get("offer"),
                                     memory_gb=e.get("memory_gb"))

    def _label(self, node_id):
        node = self.nodes.get(node_id)
        return node.label if node else node_id

    def _on_power(self, e):
        self.receipts.power(e)

    def _on_egress(self, e):
        self.receipts.egress(e)

    # -- derived views -----------------------------------------------------

    def rate(self, now):
        """Recent tok/s, ignoring time before the current answer started decoding."""
        end = int(now)
        start = end - RATE_WINDOW_S + 1
        if self.decode_from is not None and self.request and not self.request["done"]:
            start = max(start, int(self.decode_from))
        span = end - start + 1
        if span <= 0:
            return None
        total = sum(self.bins.get(s, 0) for s in range(start, end + 1))
        # The current second is still filling. Count it as the elapsed fraction.
        elapsed = span - 1 + (now - end)
        return total / elapsed if elapsed >= 0.5 else None

    def series(self, now):
        """One point per second. The last one is `rate(now)`, so they agree."""
        end = int(now)
        points = []
        for s in range(end - self.history_s, end):
            total = sum(self.bins.get(x, 0) for x in range(s - RATE_WINDOW_S + 1, s + 1))
            points.append([s, round(total / RATE_WINDOW_S, 3)])
        rate = self.rate(now)
        points.append([end, round(rate, 3) if rate is not None else points[-1][1]])
        return points

    def coverage(self):
        """Layer ranges that no Mac holds or is loading, out of the largest known model.

        A Mac that is still loading its layers is not a gap, only a delay.
        `loading` counts the layers whose Mac is not up yet.
        """
        spans = [n.layers for n in self.nodes.values() if n.layers]
        if not spans:
            return dict(total=0, holes=[], loading=0)
        total = max(b for _, b in spans)
        loading = sum(b - a for n in self.nodes.values() if n.layers and n.status == "joining"
                      for a, b in [n.layers])
        covered = sorted(n.layers for n in self.nodes.values()
                         if n.layers and n.status != "down")
        holes, cursor = [], 0
        for a, b in covered:
            if a > cursor:
                holes.append([cursor, a])
            cursor = max(cursor, b)
        if cursor < total:
            holes.append([cursor, total])
        return dict(total=total, holes=holes, loading=loading)

    def _prune(self, now):
        oldest = int(now) - self.history_s - RATE_WINDOW_S
        for s in [s for s in self.bins if s < oldest]:
            del self.bins[s]
        while self.activity and self.activity[0]["end"] < now - self.activity_s:
            self.activity.popleft()

    def snapshot(self, now):
        self._prune(now)
        rate = self.rate(now)
        speedup = (rate / self.baseline_tps
                   if rate is not None and self.baseline_tps else None)
        return dict(
            now=now,
            rate=rate,
            baseline_tps=self.baseline_tps,
            speedup=speedup,
            series=self.series(now),
            nodes=[asdict(n) for n in self.nodes.values()],
            coverage=self.coverage(),
            log=list(self.log),
            request=self.request,
            steps=list(self.steps),
            activity=sorted(self.activity, key=lambda a: a["start"]),
            activity_s=self.activity_s,
            stats=dict(
                drafted=self.drafted, accepted=self.accepted,
                acceptance=self.accepted / self.drafted if self.drafted else None,
                verifications=self.verifications, prefetched=self.prefetched,
                tokens_per_verification=(self.committed / self.verifications
                                         if self.verifications else None),
                completed=self.completed, last_tps=self.last_tps),
            last_event_t=self.last_event_t,
            invalid=self.invalid,
            plan=self.plan,
            failovers=list(self.failovers),
            fleet=self.fleet,
            **self.receipts.snapshot(),
        )
