"""Answer receipts and the office meter. Stdlib only: runs without MLX or a Mac."""
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from subprocess import CompletedProcess

from dashboard.events import InvalidEvent, parse
from dashboard.receipt import PRICES, ApiPrice, ReceiptBook, Tariff, busy_seconds, fingerprint
from dashboard.server import Hub, serve
from dashboard.sources import ANSWER, simulate
from dashboard.state import Dashboard
from elastic.live import node_hosts, nodes, split_team
from elastic.meter import (Meter, Probe, Target, is_lan, parse_lsof, parse_macmon,
                           parse_powermetrics, targets)
from elastic.telemetry import EventLog, Telemetry


def ev(kind, t, **fields):
    return dict(v=1, t=t, type=kind, **fields)


def step(t, draft, accepted, committed, request=1, **extra):
    return ev("step", t, request=request, draft=draft, accepted=accepted,
              committed=committed, **extra)


NODES = (("coordinator", "coordinator", [0, 21]), ("stage1", "target", [21, 54]),
         ("stage2", "target", [54, 80]), ("drafter", "drafter", None))


def cluster(**kwargs):
    d = Dashboard(**kwargs)
    for i, (node, role, layers) in enumerate(NODES):
        d.apply(ev("node", 10 + i, node=node, status="up", role=role, label=node.upper(),
                   layers=layers))
    return d


def answer(d, *, start=100.0, end=110.0, team="Ventas", prompt_tokens=1000, tokens=500):
    """One 10 s answer where each Mac computes 4 s and the drafter 2 s."""
    d.apply(ev("request_start", start, request=1, prompt="hola", k=4, mode="branches",
               model="qwen72", prompt_tokens=prompt_tokens, team=team))
    d.apply(step(start + 1, [], 0, ["Ho"], phase="prefill"))
    activity = [dict(node=n, kind="target", start=start + 2, end=start + 6)
                for n in ("coordinator", "stage1", "stage2")]
    activity += [dict(node="drafter", kind="draft", start=start + 1, end=start + 2),
                 dict(node="drafter", kind="ahead", start=start + 1.5, end=start + 3),
                 dict(node="stage1", kind="io", start=start + 6, end=start + 9)]
    d.apply(step(start + 6, ["a", "b", "c", "d"], 3, ["a", "b", "c", "X"], activity=activity))
    d.apply(ev("request_end", end, request=1, tokens=tokens, decode_s=end - start - 1,
               total_s=end - start, tps=50.0))
    return d.receipts.receipts[-1] if d.receipts.receipts else None


class PureHelperTests(unittest.TestCase):
    def test_busy_seconds_merges_and_clips(self):
        self.assertEqual(busy_seconds([(0, 2), (1, 3), (5, 6), (9, 20)], 1, 10), 4.0)
        self.assertEqual(busy_seconds([], 0, 10), 0.0)
        self.assertEqual(busy_seconds([(20, 30)], 0, 10), 0.0)

    def test_prices(self):
        qwen, haiku = PRICES[0], PRICES[1]
        self.assertTrue(qwen.same_model)
        self.assertFalse(haiku.same_model)
        self.assertAlmostEqual(qwen.cost(1_000_000, 1_000_000), 0.76)
        self.assertAlmostEqual(ApiPrice("x", 2, 10, False, 0.5).cost(1e6, 1e6, batch=True), 6.0)
        self.assertEqual({p.batch_discount for p in PRICES[1:]}, {0.5})

    def test_fingerprint_ignores_itself_and_tracks_content(self):
        r = dict(id=1, tokens=5)
        self.assertEqual(fingerprint(r), fingerprint(dict(r, fingerprint="old")))
        self.assertNotEqual(fingerprint(r), fingerprint(dict(r, tokens=6)))
        self.assertEqual(len(fingerprint(r)), 12)


class ReceiptTests(unittest.TestCase):
    def test_estimates_are_labelled_and_egress_is_assumed(self):
        d = cluster()
        r = answer(d)
        self.assertEqual((r["id"], r["team"], r["tokens"], r["tps"]), (1, "Ventas", 500, 50.0))
        self.assertEqual((r["drafted"], r["accepted"], r["acceptance"]), (4, 3, 0.75))
        macs = {m["node"]: m for m in r["macs"]}
        self.assertEqual(list(macs), ["coordinator", "stage1", "stage2", "drafter"])
        self.assertEqual(macs["stage1"]["layers"], [21, 54])
        # io time is waiting, not computing. Drafter intervals overlap.
        self.assertEqual(macs["stage1"]["busy_s"], 4.0)
        self.assertEqual(macs["drafter"]["busy_s"], 2.0)
        # 4 s at 30 W + 6 s at 5 W per stage; 2 s busy + 8 s idle on the drafter.
        self.assertEqual(macs["stage1"]["energy_j"], 150.0)
        self.assertEqual(macs["drafter"]["energy_j"], 100.0)
        self.assertEqual(r["energy"]["joules"], 550.0)
        self.assertEqual(r["energy"]["measured"], [])
        self.assertEqual(r["energy"]["tokens_per_joule"], round(500 / 550, 4))
        self.assertAlmostEqual(r["electricity_usd"], 550 / 3.6e6 * 0.15, places=8)
        self.assertAlmostEqual(sum(m["electricity_usd"] for m in r["macs"]),
                               r["electricity_usd"], places=7)
        self.assertAlmostEqual(macs["stage1"]["electricity_usd"], 150 / 3.6e6 * 0.15, places=8)
        self.assertEqual(r["egress"]["status"], "assumed")
        self.assertEqual(r["egress"]["bytes"], 0)
        # 500 output tokens + 1000 prompt tokens at 0.1.
        self.assertEqual(r["credits"], 600)
        qwen = r["compare"][0]
        self.assertAlmostEqual(qwen["usd"], (1000 * 0.36 + 500 * 0.40) / 1e6)
        self.assertIsNone(qwen["batch_usd"])
        opus = r["compare"][-1]
        self.assertAlmostEqual(opus["batch_usd"], opus["usd"] / 2)
        self.assertEqual(r["fingerprint"], fingerprint(r))

    def test_measured_power_and_verified_egress(self):
        d = cluster()
        for t in (99.0, 103.0, 107.0, 125.0):  # the last one is outside the answer
            for node in ("coordinator", "stage1", "stage2"):
                d.apply(ev("power", t, node=node, watts=20.0 + (t > 120) * 100, source="macmon"))
        for node, _, _ in NODES:
            d.apply(ev("egress", 104.0, node=node, connections=2, external=[], source="lsof"))
        r = answer(d)
        macs = {m["node"]: m for m in r["macs"]}
        self.assertEqual(macs["stage1"]["energy"], "measured")
        self.assertEqual(macs["stage1"]["energy_j"], 200.0)  # 20 W for 10 s
        self.assertEqual(macs["stage1"]["power_source"], "macmon")
        self.assertEqual(macs["drafter"]["energy"], "estimated")
        self.assertEqual(r["energy"]["estimated"], ["drafter"])
        g = r["egress"]
        self.assertEqual((g["status"], g["bytes"], g["connections"]), ("verified", 0, 8))
        self.assertEqual(g["sources"], ["lsof"])

    def test_outside_connection_is_never_zero_bytes(self):
        d = cluster()
        for node in ("coordinator", "stage1"):
            d.apply(ev("egress", 105.0, node=node, connections=3,
                       external=["17.253.1.1:443"] if node == "stage1" else []))
        r = answer(d)
        self.assertEqual(r["egress"]["status"], "external")
        self.assertIsNone(r["egress"]["bytes"])
        self.assertEqual(r["egress"]["external"], ["17.253.1.1:443"])

    def test_partial_checks_and_stale_checks(self):
        d = cluster()
        d.apply(ev("egress", 50.0, node="stage2", connections=1, external=["8.8.8.8:53"]))
        d.apply(ev("egress", 108.0, node="coordinator", connections=1, external=[]))
        r = answer(d)
        # The old outside connection is long before the answer and does not count.
        self.assertEqual(r["egress"]["status"], "partial")
        self.assertEqual(r["egress"]["checked"], ["coordinator"])

    def test_ledger_default_team_and_session_reset(self):
        d = cluster(receipts=ReceiptBook(Tariff(default_team="Sin equipo")))
        answer(d, team="Legal", tokens=10, prompt_tokens=0)
        d.apply(ev("request_start", 200, request=2, prompt="x"))
        d.apply(ev("request_end", 201, request=2, tokens=4))
        snap = d.snapshot(202)
        self.assertEqual([r["id"] for r in snap["receipts"]], [2, 1])
        self.assertEqual(snap["receipts"][0]["team"], "Sin equipo")
        self.assertEqual(snap["receipts"][0]["prompt_tokens"], None)
        self.assertEqual([(x["team"], x["credits"]) for x in snap["ledger"]],
                         [("Legal", 10), ("Sin equipo", 4)])
        d.apply(ev("session", 300))
        self.assertEqual((d.snapshot(301)["receipts"], d.snapshot(301)["ledger"]), ([], []))

    def test_end_without_start_makes_no_receipt(self):
        d = cluster()
        d.apply(ev("request_end", 5, request=9, tokens=3))
        self.assertEqual(d.snapshot(6)["receipts"], [])

    def test_mac_that_joins_mid_answer_is_listed(self):
        d = Dashboard()
        d.apply(ev("node", 1, node="stage1", status="up", role="target", label="S", layers=[0, 80]))
        d.apply(ev("request_start", 100, request=1))
        d.apply(ev("node", 101, node="drafter", status="up", role="drafter", label="D"))
        d.apply(step(102, ["a"], 1, ["a", "b"],
                     activity=[dict(node="drafter", kind="draft", start=101, end=102)]))
        d.apply(ev("request_end", 103, request=1, tokens=2))
        self.assertEqual([m["node"] for m in d.snapshot(104)["receipts"][0]["macs"]],
                         ["stage1", "drafter"])


class EventTests(unittest.TestCase):
    def test_meter_events(self):
        self.assertEqual(parse(json.dumps(ev("power", 1, node="a", watts=12.5)))["watts"], 12.5)
        self.assertEqual(parse(json.dumps(ev("egress", 1, node="a", external=[])))["node"], "a")
        bad = [ev("power", 1, node="a"), ev("power", 1, node="a", watts=-1),
               ev("power", 1, node="a", watts="3"), ev("egress", 1, node="a", external="x"),
               ev("egress", 1, node="a", external=[], connections=-2),
               ev("request_start", 1, request=1, team=5)]
        for event in bad:
            with self.assertRaises(InvalidEvent, msg=event):
                parse(json.dumps(event))


class ProducerTests(unittest.TestCase):
    def test_split_team(self):
        self.assertEqual(split_team("@ventas ¿cuánto vendimos?\n"),
                         ("ventas", "¿cuánto vendimos?"))
        self.assertEqual(split_team("hola @ventas", "legal"), ("legal", "hola @ventas"))
        self.assertEqual(split_team("@solo", "legal"), ("legal", "@solo"))

    def test_node_hosts_and_meter_targets(self):
        hosts = ["m5", "chiara@mbp", "martin"]
        self.assertEqual(node_hosts(hosts), {"stage1": "chiara@mbp", "stage2": "martin",
                                             "drafter": "m5"})
        # The meter must use the same node ids as the dashboard rows.
        self.assertEqual({n[0] for n in nodes(hosts, [None] * 3)} - {"coordinator"},
                         set(node_hosts(hosts)))
        self.assertEqual([(t.node, t.host) for t in targets(hosts)],
                         [("coordinator", None), ("stage1", "chiara@mbp"),
                          ("stage2", "martin"), ("drafter", "m5")])
        self.assertEqual(Target("coordinator").argv("true")[:2], ["/bin/sh", "-c"])
        remote = Target("stage1", "chiara@mbp").argv("true")
        self.assertEqual(remote[0], "ssh")
        self.assertIn("chiara@mbp", remote)

    def test_event_log_appends_without_a_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.jsonl"
            with Telemetry(path, clock=lambda: 1.0) as tel:
                tel.request_start(prompt="x", team="Legal")
                with EventLog(path, clock=lambda: 2.0) as log:
                    log.emit("power", node="a", watts=3.0)
            events = [parse(line) for line in path.read_text().splitlines()]
        self.assertEqual([e["type"] for e in events], ["session", "request_start", "power"])
        self.assertEqual(events[1]["team"], "Legal")


class MeterParseTests(unittest.TestCase):
    def test_power_parsers(self):
        self.assertEqual(parse_macmon('{"chip_power": 12.5, "sys_power": 20}'), 12.5)
        self.assertEqual(parse_macmon('{"all_power": 3}'), 3.0)
        self.assertIsNone(parse_macmon('{"chip_power": 0}'))  # VM: no counters
        self.assertIsNone(parse_macmon("not json"))
        self.assertIsNone(parse_macmon("[1]"))
        self.assertEqual(parse_powermetrics("Combined Power (CPU + GPU + ANE): 23456 mW"), 23.456)
        self.assertIsNone(parse_powermetrics("GPU Power: 9000 mW"))

    def test_lan_and_lsof(self):
        for host in ("192.168.0.4", "10.1.2.3", "172.16.0.9", "127.0.0.1", "[::1]",
                     "fe80::1%en0", "169.254.3.3"):
            self.assertTrue(is_lan(host), host)
        for host in ("8.8.8.8", "17.253.1.1", "api.example.com"):
            self.assertFalse(is_lan(host), host)
        text = (
            "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
            "python 10 u 3u IPv4 0x1 0t0 TCP *:8765 (LISTEN)\n"
            "ssh 11 u 3u IPv4 0x2 0t0 TCP 192.168.0.2:50000->192.168.0.7:22 (ESTABLISHED)\n"
            "ssh 12 u 3u IPv6 0x3 0t0 TCP [fe80::1]:50001->[fe80::2]:22 (ESTABLISHED)\n"
            "python 13 u 9u IPv4 0x4 0t0 TCP 192.168.0.2:50002->17.253.1.1:443 (ESTABLISHED)\n"
            "python 13 u 9u IPv4 0x5 0t0 UDP *:5353\n")
        self.assertEqual(parse_lsof(text), (3, ["17.253.1.1:443"]))
        self.assertEqual(parse_lsof(""), (0, []))


class Collect:
    """EventLog stand-in that keeps events in memory and can stop the meter."""

    def __init__(self, stop_after=None):
        self.events = []
        self.stop_after = stop_after
        self.meter = None

    def emit(self, kind, **fields):
        self.events.append((kind, fields))
        if self.stop_after and len(self.events) >= self.stop_after:
            self.meter.stop.set()


class MeterTests(unittest.TestCase):
    def fake(self, name, script):
        """A probe whose command is a tiny Python program instead of macmon."""
        return Probe(name, (sys.executable, "-c", script), parse_macmon)

    def test_falls_back_to_the_next_probe_and_streams(self):
        log = Collect(stop_after=4)
        silent = self.fake("rota", "import time; print('no data', flush=True); time.sleep(30)")
        good = self.fake("buena", "import json\n"
                                  "for w in (5, 0, 7): print(json.dumps({'chip_power': w}))")
        log.meter = meter = Meter(log, [], probes=(silent, good), first_sample_s=0.5, retry_s=0.01)
        started = time.monotonic()
        meter.watch_power(Target("coordinator"))
        sample = lambda w: ("power", dict(node="coordinator", watts=w, source="buena"))
        # The stream ended after two samples, so the meter reconnected once.
        self.assertEqual(log.events, [sample(5.0), sample(7.0)] * 2)
        # Killing the silent probe's shell also stopped its 30 s sleep.
        self.assertLess(time.monotonic() - started, 10)

    def test_no_probe_reports_and_emits_nothing(self):
        log, err = Collect(), io.StringIO()
        meter = Meter(log, [], probes=(self.fake("nada", "pass"),), first_sample_s=0.5, err=err)
        meter.watch_power(Target("coordinator"))
        self.assertEqual(log.events, [])
        self.assertIn("estima", err.getvalue())

    def test_egress_check(self):
        log = Collect()
        out = "H\nssh 1 u 3u IPv4 0 0t0 TCP 10.0.0.2:1->8.8.8.8:443 (ESTABLISHED)\n"
        meter = Meter(log, [], run=lambda *a, **k: CompletedProcess(a, 0, out, ""))
        meter.check_egress(Target("stage1", "host"))
        self.assertEqual(log.events, [("egress", dict(node="stage1", connections=1,
                                                      external=["8.8.8.8:443"], source="lsof"))])
        # A failed SSH is no check at all, so the receipt can't call it verified.
        failed = Meter(log, [], run=lambda *a, **k: CompletedProcess(a, 255, "", "x"))
        failed.check_egress(Target("stage1", "host"))
        self.assertEqual(len(log.events), 1)


class EndToEndTests(unittest.TestCase):
    def test_simulation_produces_labelled_receipts(self):
        clock = [1000.0]
        stop = threading.Event()
        d = Dashboard()
        sleep = lambda s: clock.__setitem__(0, clock[0] + s)
        for i, line in enumerate(simulate(stop, clock=lambda: clock[0], sleep=sleep)):
            d.apply(parse(line))
            if len(d.receipts.receipts) >= 3:
                break
            self.assertLess(i, 2000)
        receipts = list(d.receipts.receipts)
        self.assertEqual([r["team"] for r in receipts], ["Ventas", "Legal", "Producto"])
        first = receipts[0]
        self.assertEqual(first["energy"]["estimated"], [])
        self.assertEqual({m["power_source"] for m in first["macs"]}, {"simulado"})
        self.assertEqual(first["egress"]["status"], "verified")
        self.assertEqual(first["tokens"], len(ANSWER))

    def test_receipts_endpoint(self):
        hub = Hub(cluster(), "live", clock=lambda: 120.0)
        answer(hub.dashboard)
        server = serve(hub, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urllib.request.urlopen(base + "/api/receipts") as r:
                receipts = json.load(r)
            with urllib.request.urlopen(base + "/api/state") as r:
                state = json.load(r)
        finally:
            hub.stop.set()
            server.shutdown()
            server.server_close()
        self.assertEqual([x["id"] for x in receipts], [1])
        self.assertEqual(state["receipts"][0]["fingerprint"], receipts[0]["fingerprint"])
        self.assertEqual(state["ledger"][0]["team"], "Ventas")


if __name__ == "__main__":
    unittest.main()
