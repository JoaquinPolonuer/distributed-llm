"""A receipt for every answer: who served it, what it cost and where its data went.

`ReceiptBook` folds the same telemetry events as `state.Dashboard` and, like
it, never reads the clock or touches I/O. Every price and assumption lives
in `PRICES` and `Tariff`, so updating a number is a one-line change and the
receipt can always say where a number came from.

Honesty rules, because the receipt is shown on stage:
- Energy is "medida" only for Macs that sent `power` samples during the
  answer. The rest is estimated from their activity and labelled as such.
- "0 bytes salieron de la oficina" is "verificado" only when every Mac that
  served the answer reported an `egress` check during it with no connection
  outside the LAN. Without checks it is labelled an assumption.
- Claude rows are a comparable frontier API, not the same model.
"""
import hashlib
import json
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass

# -- prices and assumptions ---------------------------------------------------

PRICES_AS_OF = "2026-12-13"


@dataclass(frozen=True)
class ApiPrice:
    """Public per-token price of a hosted API, in USD per million tokens."""
    name: str
    input_per_m: float
    output_per_m: float
    same_model: bool          # the same open model, hosted by someone else
    batch_discount: float = 0.0  # 0.5: the batch API charges half
    source: str = ""

    def cost(self, prompt_tokens, output_tokens, *, batch=False):
        usd = (prompt_tokens * self.input_per_m + output_tokens * self.output_per_m) / 1e6
        return usd * (1 - self.batch_discount) if batch else usd


CLAUDE = "Claude API, precios de lista; Message Batches cobra la mitad"
PRICES = (
    ApiPrice("Qwen2.5-72B en OpenRouter", 0.36, 0.40, True,
             source="openrouter.ai/qwen/qwen-2.5-72b-instruct (DeepInfra)"),
    ApiPrice("Claude Haiku 5.5", 0.10, 0.50, False, 0.5, CLAUDE + " (prompts de hasta 100K)"),
    ApiPrice("Claude Sonnet 5.5", 2.00, 10.00, False, 0.5, CLAUDE),
    ApiPrice("Claude Opus 5.5", 4.00, 20.00, False, 0.5, CLAUDE),
)


@dataclass(frozen=True)
class Tariff:
    """Local costs and the assumptions behind estimates. All overridable from the CLI."""
    usd_per_kwh: float = 0.15
    # Estimated chip power when no sample arrived. An M4 Pro draws about
    # 20 W of GPU and 50 W of CPU+GPU flat out (eclecticlight.co, Jan 2025);
    # one pipeline stage is not flat out, so 30 W busy and 5 W waiting.
    busy_w: float = 30.0
    idle_w: float = 5.0
    credits_per_output_token: float = 1.0
    # Prefill runs the whole prompt in one pass per stage, so it is much
    # cheaper per token than decoding.
    credits_per_prompt_token: float = 0.1
    default_team: str = "General"


# Activity kinds that mean a Mac is computing, as opposed to waiting (`io`).
BUSY_KINDS = ("target", "draft", "ahead")
# A sample this close to the answer still describes it (macmon samples every 1 s).
SAMPLE_SLACK_S = 2.0
# Egress checks run every few seconds, so a check this close still counts.
EGRESS_SLACK_S = 6.0


# -- pure helpers -------------------------------------------------------------

def busy_seconds(intervals, start, end):
    """Length of the union of (start, end) intervals clipped to [start, end]."""
    clipped = sorted((max(a, start), min(b, end)) for a, b in intervals if b > start and a < end)
    total, cursor = 0.0, start
    for a, b in clipped:
        a = max(a, cursor)
        if b > a:
            total += b - a
            cursor = b
    return total


def fingerprint(receipt):
    """Short SHA-256 of the receipt's content. A checksum, not a signature."""
    body = {k: v for k, v in receipt.items() if k != "fingerprint"}
    data = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()[:12]


def _round(x, digits=6):
    return None if x is None else round(x, digits)


# -- the book -----------------------------------------------------------------

class _Open:
    """What we learn about one answer while it is being generated."""

    def __init__(self, e, nodes, default_team):
        self.id = e["request"]
        self.started = e["t"]
        self.team = e.get("team") or default_team
        self.model = e.get("model")
        self.k = e.get("k", 0)
        self.mode = e.get("mode")
        self.prompt_tokens = e.get("prompt_tokens")
        self.drafted = 0
        self.accepted = 0
        self.intervals = defaultdict(list)
        # Macs that were serving when the answer started. Any Mac that later
        # shows activity joins the list.
        self.nodes = [n for n in nodes.values() if n.status == "up"]


class ReceiptBook:
    def __init__(self, tariff=Tariff(), prices=PRICES, *, keep=20, sample_window_s=900):
        self.tariff = tariff
        self.prices = prices
        self.keep = keep
        self.sample_window_s = sample_window_s
        self.power_samples = defaultdict(lambda: deque(maxlen=2000))
        self.egress_checks = defaultdict(lambda: deque(maxlen=500))
        self.reset()

    def reset(self):
        """Forget answers and the ledger. Meter samples describe the Macs, so they stay."""
        self.open = None
        self.receipts = deque(maxlen=self.keep)
        self.ledger = {}
        # Unlike the rolling receipt window, costs cover the entire session.
        self.costs = dict(api=0., electricity=0., answers=0, excluded=0,
                          estimated=0, tokens=0, prices_as_of=PRICES_AS_OF)

    # -- meter events --------------------------------------------------------

    def power(self, e):
        samples = self.power_samples[e["node"]]
        samples.append((e["t"], float(e["watts"]), e.get("source") or "medidor"))
        while samples and samples[0][0] < e["t"] - self.sample_window_s:
            samples.popleft()

    def egress(self, e):
        checks = self.egress_checks[e["node"]]
        checks.append((e["t"], int(e.get("connections", 0)), list(e["external"]),
                       e.get("source") or "lsof"))
        while checks and checks[0][0] < e["t"] - self.sample_window_s:
            checks.popleft()

    # -- answer lifecycle ----------------------------------------------------

    def start(self, e, nodes):
        self.open = _Open(e, nodes, self.tariff.default_team)

    def step(self, e):
        if self.open is None or self.open.id != e["request"]:
            return
        if e.get("phase") != "prefill":
            self.open.drafted += len(e["draft"])
            self.open.accepted += e["accepted"]
        for a in e.get("activity", ()):
            if a["kind"] in BUSY_KINDS:
                self.open.intervals[a["node"]].append((a["start"], a["end"]))

    def finish(self, e, nodes):
        """Close the answer and return its receipt, or None if we never saw it start."""
        r, self.open = self.open, None
        if r is None or r.id != e["request"]:
            return None
        end = max(e["t"], r.started)
        tokens = e.get("tokens", 0)
        prompt_tokens = r.prompt_tokens or 0
        served = {n.id: n for n in r.nodes}
        for node_id in r.intervals:
            if node_id not in served and node_id in nodes:
                served[node_id] = nodes[node_id]
        macs = [self._mac(n, r, end) for n in served.values()]
        joules = sum(m["energy_j"] for m in macs)
        measured = [m["node"] for m in macs if m["energy"] == "measured"]
        kwh = joules / 3.6e6
        compare = [dict(name=p.name, same_model=p.same_model,
                        usd=_round(p.cost(prompt_tokens, tokens)),
                        batch_usd=_round(p.cost(prompt_tokens, tokens, batch=True))
                        if p.batch_discount else None,
                        source=p.source)
                   for p in self.prices]
        t = self.tariff
        credits = math.ceil(tokens * t.credits_per_output_token
                            + prompt_tokens * t.credits_per_prompt_token)
        receipt = dict(
            id=r.id, team=r.team, model=r.model, k=r.k, mode=r.mode,
            started=r.started, ended=end,
            prompt_tokens=r.prompt_tokens, tokens=tokens, tps=e.get("tps"),
            decode_s=e.get("decode_s"),
            drafted=r.drafted, accepted=r.accepted,
            acceptance=r.accepted / r.drafted if r.drafted else None,
            macs=macs,
            energy=dict(joules=round(joules, 1), wh=round(joules / 3600, 4),
                        measured=measured,
                        estimated=[m["node"] for m in macs if m["energy"] != "measured"],
                        tokens_per_joule=_round(tokens / joules, 4) if joules else None,
                        busy_w=t.busy_w, idle_w=t.idle_w),
            electricity_usd=_round(kwh * t.usd_per_kwh, 8),
            usd_per_kwh=t.usd_per_kwh,
            compare=compare, prices_as_of=PRICES_AS_OF,
            egress=self._egress(list(served), r.started, end),
            credits=credits,
        )
        receipt["fingerprint"] = fingerprint(receipt)
        self.receipts.append(receipt)
        price = next((p for p in self.prices if p.same_model), None)
        # The pinned comparison tariff only covers the 72B. Missing inputs and
        # aborted jobs must not count as free tokens or additional savings.
        if (price and re.search(r"qwen(?:2[.]5)?[-_ ]?72b?\b", str(r.model), re.I)
                and isinstance(r.prompt_tokens, int) and r.prompt_tokens >= 0 and tokens > 0):
            self.costs["api"] += price.cost(prompt_tokens, tokens)
            self.costs["electricity"] += kwh * t.usd_per_kwh
            self.costs["answers"] += 1
            self.costs["estimated"] += bool(receipt["energy"]["estimated"])
            self.costs["tokens"] += prompt_tokens + tokens
        else:
            self.costs["excluded"] += 1
        entry = self.ledger.setdefault(r.team, dict(credits=0, answers=0, tokens=0))
        entry["credits"] += credits
        entry["answers"] += 1
        entry["tokens"] += tokens
        return receipt

    # -- parts of a receipt ----------------------------------------------------

    def _mac(self, node, r, end):
        window = end - r.started
        busy = busy_seconds(r.intervals.get(node.id, ()), r.started, end)
        samples = [(t, w, s) for t, w, s in self.power_samples.get(node.id, ())
                   if r.started - SAMPLE_SLACK_S <= t <= end + SAMPLE_SLACK_S]
        if samples and window > 0:
            watts = sum(w for _, w, _ in samples) / len(samples)
            energy, how, source = watts * window, "measured", samples[-1][2]
        else:
            energy = busy * self.tariff.busy_w + (window - busy) * self.tariff.idle_w
            how, source = "estimated", None
        return dict(node=node.id, label=node.label, role=node.role, layers=node.layers,
                    busy_s=round(busy, 3), energy_j=round(energy, 1), energy=how,
                    power_source=source,
                    electricity_usd=_round(energy / 3.6e6 * self.tariff.usd_per_kwh, 8))

    def _egress(self, served, start, end):
        """Verdict on data leaving the LAN while the answer was generated."""
        checked, external, connections, sources = [], set(), 0, set()
        for node in served:
            hits = [c for c in self.egress_checks.get(node, ())
                    if start - EGRESS_SLACK_S <= c[0] <= end + EGRESS_SLACK_S]
            if hits:
                checked.append(node)
                # The busiest check per Mac: the same sockets show up in every check.
                connections += max(c[1] for c in hits)
                for c in hits:
                    external.update(c[2])
                    sources.add(c[3])
        if external:
            status = "external"
        elif checked and len(checked) == len(served):
            status = "verified"
        elif checked:
            status = "partial"
        else:
            status = "assumed"
        return dict(status=status, bytes=None if external else 0,
                    checked=checked, nodes=served, connections=connections,
                    external=sorted(external), sources=sorted(sources))

    # -- views ---------------------------------------------------------------

    def snapshot(self, n=5):
        return dict(costs=self.costs.copy(), receipts=list(self.receipts)[-n:][::-1],
                    ledger=[dict(team=k, **v) for k, v in
                            sorted(self.ledger.items(), key=lambda kv: -kv[1]["credits"])])
