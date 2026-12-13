"""Stage dashboard and its telemetry feed. Stdlib only: runs without MLX."""
import json
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from dashboard.events import InvalidEvent, parse
from dashboard.server import Hub, serve
from dashboard.sources import follow, replay, simulate
from dashboard.state import Dashboard
from elastic.live import label, nodes, session
from elastic.telemetry import Telemetry


def ev(kind, t, **fields):
    return dict(v=1, t=t, type=kind, **fields)


def step(t, draft, accepted, committed, request=1, **extra):
    return ev("step", t, request=request, draft=draft, accepted=accepted,
              committed=committed, **extra)


class FakeClock:
    """Time that only moves when the code under test sleeps."""

    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class EventTests(unittest.TestCase):
    def test_valid_blank_and_unknown(self):
        line = json.dumps(step(1.0, ["a", "b"], 1, ["a", "c"]))
        self.assertEqual(parse(line)["accepted"], 1)
        self.assertIsNone(parse("   "))
        # Newer producers may add types. Older screens skip them.
        self.assertIsNone(parse(json.dumps(ev("gpu", 1.0, load=0.5))))

    def test_rejects_malformed(self):
        bad = [
            "{not json",
            "[1, 2]",
            json.dumps(dict(v=2, t=1, type="step")),
            json.dumps(dict(v=1, type="request_start", request=1)),
            json.dumps(dict(v=1, t=float("nan"), type="request_start", request=1)),
            json.dumps(ev("node", 1, node="a", status="lost", role="target")),
            json.dumps(ev("node", 1, node="a", status="up", role="target", layers=[5, 2])),
            json.dumps(step(1, ["a"], 2, ["a", "b"])),
            json.dumps(step(1, ["a", "b"], 2, ["a"])),
            json.dumps(step(1, ["a", 3], 0, ["x"])),
            json.dumps(ev("request_end", 1, request=1)),
            json.dumps(step(1, ["a"], True, ["a", "b"])),
            json.dumps(ev("node", 1, node="a", status="up", role="target", layers=[False, True])),
            json.dumps(step(1, [], 0, ["a"], activity=[dict(node="x")])),
            json.dumps(step(1, [], 0, ["a"], activity=[dict(node="x", kind="io", start=2, end=1)])),
            json.dumps(step(1, [], 0, ["a"], activity="busy")),
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(InvalidEvent):
                parse(line)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.d = Dashboard(baseline_tps=3.0)
        for i, (node, role, layers) in enumerate((("coordinator", "coordinator", [0, 21]),
                                                  ("stage1", "target", [21, 54]),
                                                  ("stage2", "target", [54, 80]),
                                                  ("drafter", "drafter", None))):
            self.d.apply(ev("node", 10 + i, node=node, status="up", role=role,
                            label=node.upper(), layers=layers))

    def test_token_states(self):
        d = self.d
        d.apply(ev("request_start", 100, request=1, prompt="hola", k=3, mode="branches"))
        d.apply(step(100.5, [], 0, ["Hola"], phase="prefill"))
        d.apply(step(101.0, [" a", " b", " c"], 1, [" a", " X"], prefetched=True))
        d.apply(step(101.5, [" d", " e"], 2, [" d", " e", " f"]))
        states = [[(t["text"], t["state"]) for t in s["tokens"]] for s in d.snapshot(102)["steps"]]
        self.assertEqual(states, [
            [("Hola", "target")],
            [(" a", "accepted"), (" b", "rejected"), (" c", "rejected"), (" X", "correction")],
            [(" d", "accepted"), (" e", "accepted"), (" f", "bonus")],
        ])
        stats = d.snapshot(102)["stats"]
        # The prefill token is not a verification of drafted tokens.
        self.assertEqual((stats["drafted"], stats["accepted"], stats["verifications"]), (5, 3, 2))
        self.assertAlmostEqual(stats["acceptance"], 0.6)
        self.assertAlmostEqual(stats["tokens_per_verification"], 2.5)
        self.assertEqual(stats["prefetched"], 1)
        self.assertTrue(d.snapshot(102)["steps"][1]["prefetched"])

    def test_rate_series_and_speedup(self):
        d = self.d
        d.apply(ev("request_start", 100, request=1))
        d.apply(step(100.0, [], 0, ["a"], phase="prefill"))
        for i in range(12):  # 6 tok/s for two seconds
            d.apply(step(100.25 + i / 6, ["x", "y"], 0, ["z"]))
        snap = d.snapshot(102.0)
        # The window starts at the prefill, not three seconds earlier.
        self.assertAlmostEqual(snap["rate"], 6.0, delta=0.6)
        self.assertAlmostEqual(snap["speedup"], snap["rate"] / 3.0)
        self.assertEqual(len(snap["series"]), d.history_s + 1)
        self.assertEqual(snap["series"][-1][0], 102)
        self.assertGreater(snap["series"][-2][1], 0)
        d.apply(ev("request_end", 102.1, request=1, tokens=13, tps=5.5))
        # Idle: the rate decays to zero once the window has passed.
        self.assertEqual(d.snapshot(110)["rate"], 0)
        self.assertEqual(d.snapshot(110)["stats"]["last_tps"], 5.5)
        self.assertTrue(d.snapshot(110)["request"]["done"])
        # Old buckets are dropped.
        d.snapshot(100 + d.history_s + 10)
        self.assertFalse(any(s < 105 for s in d.bins))

    def test_rate_needs_half_a_second(self):
        d = self.d
        d.apply(ev("request_start", 100, request=1))
        d.apply(step(100.1, [], 0, ["a"], phase="prefill"))
        d.apply(step(100.2, ["x"], 1, ["x", "y"]))
        self.assertIsNone(d.snapshot(100.3)["rate"])

    def test_membership_and_coverage(self):
        d = self.d
        self.assertEqual(d.snapshot(20)["coverage"], dict(total=80, holes=[], loading=0))
        d.apply(ev("node", 30, node="stage1", status="down", role="target", label="STAGE1"))
        snap = d.snapshot(31)
        self.assertEqual(snap["coverage"]["holes"], [[21, 54]])
        stage1 = next(n for n in snap["nodes"] if n["id"] == "stage1")
        # A leave without layers keeps the layers it held.
        self.assertEqual((stage1["status"], stage1["layers"], stage1["since"]), ("down", [21, 54], 30))
        d.apply(ev("node", 31, node="stage1", status="down", role="target"))
        self.assertEqual(len(d.log), 5)  # repeated status is not logged twice
        d.apply(ev("node", 40, node="stage1", status="joining", role="target"))
        # Loading is a delay, not a gap.
        self.assertEqual(d.snapshot(41)["coverage"], dict(total=80, holes=[], loading=33))
        d.apply(ev("node", 45, node="stage1", status="up", role="target"))
        self.assertEqual(d.snapshot(46)["coverage"]["holes"], [])
        self.assertEqual([e["status"] for e in d.snapshot(46)["log"]][-3:], ["down", "joining", "up"])
        d.apply(ev("node", 50, node="stage2", status="down", role="target"))
        self.assertEqual(d.snapshot(51)["coverage"]["holes"], [[54, 80]])

    def test_join_mid_request_and_trimming(self):
        d = Dashboard(max_tokens=6, activity_s=5)
        d.apply(step(10, ["a", "b"], 2, ["a", "b", "c"], request=7,
                     activity=[dict(node="drafter", kind="draft", start=9.0, end=9.5)]))
        self.assertEqual(d.snapshot(10)["request"]["id"], 7)
        for t in range(11, 14):
            d.apply(step(t, ["a", "b"], 2, ["a", "b", "c"], request=7))
        snap = d.snapshot(14.6)
        self.assertLessEqual(sum(len(s["tokens"]) for s in snap["steps"]), 6)
        self.assertEqual(snap["steps"][-1]["t"], 13)
        self.assertEqual(snap["activity"], [])  # older than activity_s
        d.apply(ev("request_start", 15, request=8))
        self.assertEqual(d.snapshot(15)["steps"], [])

    def test_new_session_starts_clean(self):
        d = self.d
        d.apply(ev("request_start", 100, request=1))
        d.apply(step(100.5, ["a"], 1, ["a", "b"]))
        d.apply(ev("request_end", 101, request=1, tokens=2, tps=4.0))
        d.reject()
        d.apply(ev("session", 200))
        snap = d.snapshot(201)
        self.assertEqual((snap["nodes"], snap["steps"], snap["log"], snap["request"]), ([], [], [], None))
        self.assertEqual((snap["stats"]["completed"], snap["stats"]["drafted"]), (0, 0))
        self.assertEqual(snap["rate"], 0)
        self.assertEqual(snap["invalid"], 1)  # feed health is not per run

    def test_last_chart_point_matches_headline(self):
        d = self.d
        d.apply(ev("request_start", 100, request=1))
        d.apply(step(100.0, [], 0, ["a"], phase="prefill"))
        for i in range(40):
            d.apply(step(100.05 + i / 8, ["x"], 0, ["z"]))
        snap = d.snapshot(105.1)
        self.assertAlmostEqual(snap["series"][-1][1], snap["rate"], places=3)
        self.assertAlmostEqual(snap["series"][-2][1], 8.0, delta=0.5)

    def test_rejected_lines_are_counted(self):
        self.d.reject()
        self.assertEqual(self.d.snapshot(1)["invalid"], 1)


class SourceTests(unittest.TestCase):
    def test_follow_partial_lines_truncation_and_late_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.jsonl"
            stop = threading.Event()
            writes = [lambda: None,  # file does not exist yet
                      lambda: path.write_text("one\ntw"),
                      lambda: path.write_text("one\ntwo\nthree\n"),
                      lambda: path.write_text("new\n")]  # truncated by a new run

            def sleep(_):
                if writes:
                    writes.pop(0)()
                else:
                    stop.set()

            self.assertEqual(list(follow(path, stop, sleep=sleep)),
                             ["one", "two", "three", "new"])

    def test_replay_keeps_pace_and_shifts_time(self):
        clock = FakeClock(5000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.jsonl"
            rows = [ev("request_start", 100, request=1),
                    step(102, ["a"], 1, ["a", "b"],
                         activity=[dict(node="drafter", kind="draft", start=101, end=102)]),
                    ev("request_end", 104, request=1, tokens=2),
                    ev("request_start", 3600, request=1)]  # next run, an hour later
            path.write_text("\n".join(map(json.dumps, rows)) + "\nnot json\n")
            out = []
            for line in replay(path, threading.Event(), speed=2, clock=clock, sleep=clock.sleep):
                out.append((clock(), json.loads(line)))
        # Half speed in seconds of recording; the hour-long pause is cut to 3 s.
        self.assertEqual([round(t - 5000, 3) for t, _ in out], [0, 1, 2, 3.5])
        self.assertEqual([e["t"] for _, e in out], [5000, 5001, 5002, 5003.5])
        self.assertEqual(out[1][1]["activity"][0]["start"], 5000.5)
        self.assertEqual(out[1][1]["activity"][0]["end"], 5001)

    def test_simulation_is_valid_and_exercises_every_view(self):
        clock = FakeClock()
        stop = threading.Event()
        d = Dashboard()
        seen = set()
        for i, line in enumerate(simulate(stop, clock=clock, sleep=clock.sleep)):
            event = parse(line)
            d.apply(event)
            seen.add((event["type"], event.get("status")))
            if i > 400:
                break
        self.assertIn(("node", "down"), seen)
        self.assertIn(("node", "joining"), seen)
        self.assertIn(("request_end", None), seen)
        stats = d.snapshot(clock())["stats"]
        self.assertTrue(0.5 < stats["acceptance"] < 0.95)
        states = {t["state"] for s in d.steps for t in s["tokens"]}
        self.assertTrue({"accepted", "rejected"} <= states)
        # A rejected proposal is never what the 72B committed instead.
        for s in d.steps:
            rejected = [t["text"] for t in s["tokens"] if t["state"] == "rejected"]
            fixed = [t["text"] for t in s["tokens"] if t["state"] == "correction"]
            if rejected and fixed:
                self.assertNotEqual(rejected[0], fixed[0])


class TelemetryTests(unittest.TestCase):
    def test_writer_round_trip_into_dashboard(self):
        clock = FakeClock(2000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "live.jsonl"
            with Telemetry(path, lambda t: f"<{t}>", ("coordinator", "stage1"),
                           clock=clock, perf=lambda: 50.0) as tel:
                tel.node("coordinator", "up", role="coordinator", label="coord", layers=(0, 40))
                with self.assertRaises(ValueError):
                    tel.node("x", "gone", role="target")
                self.assertEqual(tel.request_start(prompt="¿hola?", k=2, mode="one"), 1)
                tel.on_step(dict(phase="prefill", verify_s=0.3), [], [7], [])
                tel.on_step(dict(accepted=1, hit=True, draft_s=0.1, verify_s=0.2), [1, 2], [1, 9],
                            [[1, "target", 50.5, 51.0], [5, "draft", 50.0, 50.2]])
                tel.request_end(dict(ids=[7, 1, 9], decode_s=0.5, total_s=0.8))
            tel.emit("late", x=1)  # closed: silently ignored
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertIn("¿hola?", lines[2])  # readable UTF-8, not escaped
        events = [parse(line) for line in lines]
        self.assertEqual([e["type"] for e in events],
                         ["session", "node", "request_start", "step", "step", "request_end"])
        decode = events[4]
        self.assertEqual(decode["draft"], ["<1>", "<2>"])
        self.assertEqual(decode["committed"], ["<1>", "<9>"])
        self.assertTrue(decode["prefetched"])
        # perf_counter 50 maps to wall clock 2000. Unknown lanes keep a name.
        self.assertEqual(decode["activity"][0], dict(node="stage1", kind="target",
                                                     start=2000.5, end=2001.0))
        self.assertEqual(decode["activity"][1]["node"], "lane5")
        self.assertEqual(events[-1]["tps"], 4.0)
        d = Dashboard()
        for e in events:
            d.apply(e)
        snap = d.snapshot(2001)
        self.assertEqual(snap["stats"]["acceptance"], 0.5)
        self.assertEqual(snap["nodes"][0]["layers"], [0, 40])

    def test_committed_text_survives_split_characters(self):
        # Byte-level BPE: "¿" is two tokens; alone each one decodes to U+FFFD.
        pieces = {1: b"\xc2", 2: b"\xbf", 3: b"hola", 4: b" mundo"}
        decode = lambda ids: b"".join(pieces[i] for i in ids).decode("utf-8", "replace")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.jsonl"
            with Telemetry(path, lambda t: decode([t]), decode=decode) as tel:
                tel.on_step(dict(phase="prefill"), [], [1], [])
                tel.on_step(dict(accepted=2), [2, 3, 1], [2, 3, 4], [])
                tel.on_step(dict(phase="prefill"), [], [3], [])  # next answer
            events = [parse(line) for line in path.read_text().splitlines()]
        self.assertEqual(events[1]["committed"], [""])
        self.assertEqual(events[2]["committed"], ["¿", "hola", " mundo"])
        self.assertEqual(events[2]["draft"][2], "\ufffd")  # rejected drafts stay per token
        self.assertEqual(events[3]["committed"], ["hola"])
        d = Dashboard()
        for e in events[:3]:
            d.apply(e)
        text = "".join(t["text"] for s in d.steps for t in s["tokens"] if t["state"] != "rejected")
        self.assertEqual(text, "¿hola mundo")

    def test_live_node_labels_hide_users(self):
        self.assertEqual(label("ana@m5-de-ana.local"), "m5-de-ana")
        self.assertEqual(label("mac-martin"), "mac-martin")
        listed = nodes(["u@m5", "u@chiara", "u@martin"], [(0, 21), (21, 54), (54, 80)])
        self.assertEqual([(n, r, name) for n, r, name, _ in listed],
                         [("coordinator", "coordinator", "coordinadora"),
                          ("stage1", "target", "chiara"), ("stage2", "target", "martin"),
                          ("drafter", "drafter", "m5")])
        self.assertEqual(listed[2][3], (54, 80))


class Process:
    def __init__(self, gone):
        self.gone = gone

    def wait(self, timeout=None):
        if not self.gone:
            raise subprocess.TimeoutExpired("ssh", timeout)


class SessionTests(unittest.TestCase):
    """What elastic.live does when a Mac leaves in the middle of an answer."""

    def setUp(self):
        self.listed = nodes(["u@m5", "u@a", "u@b"], [(0, 21), (21, 54), (54, 80)])
        self.events = []
        self.telemetry = Mock()
        self.telemetry.node.side_effect = lambda *a, **k: self.events.append((a, k))

    def target(self, *gone):
        return SimpleNamespace(stages=[None, *(SimpleNamespace(process=Process(g)) for g in gone)])

    def test_drafter_loss_repeats_with_target_only(self):
        draft = SimpleNamespace(process=Process(True))
        calls = []

        def ask(prompt, d):
            calls.append((prompt, d))
            if d is not None and prompt == "b":
                raise EOFError("Se desconectó el drafter")
            return prompt.upper()

        out = list(session(iter("abc"), ask, self.target(False, False), draft,
                           self.telemetry, self.listed))
        self.assertEqual(out, ["A", "B", "C"])
        self.assertEqual(calls, [("a", draft), ("b", draft), ("b", None), ("c", None)])
        self.assertEqual(self.events, [(("drafter", "down"), dict(role="drafter", label="m5"))])

    def test_half_a_reply_counts_as_drafter_loss(self):
        def ask(prompt, d):
            if d is not None:
                json.loads('[[1, 2], 0.0')  # the line was cut mid-reply
            return "ok"

        out = list(session(iter("a"), ask, self.target(False, False),
                           SimpleNamespace(process=Process(True)), self.telemetry, self.listed))
        self.assertEqual(out, ["ok"])
        self.assertEqual(self.events[0][0], ("drafter", "down"))

    def test_target_loss_is_shown_and_fatal(self):
        draft = SimpleNamespace(process=Process(True))

        def ask(prompt, d):
            raise EOFError("Se desconectó la etapa 2")

        with self.assertRaises(EOFError):
            list(session(iter("a"), ask, self.target(False, True), draft,
                         self.telemetry, self.listed))
        self.assertEqual(self.events, [(("stage2", "down"),
                                        dict(role="target", label="b", layers=(54, 80)))])

    def test_live_drafter_is_not_blamed(self):
        def ask(prompt, d):
            raise BrokenPipeError()

        with self.assertRaises(BrokenPipeError):
            list(session(iter("a"), ask, self.target(False, False),
                         SimpleNamespace(process=Process(False)), self.telemetry, self.listed))
        self.assertEqual(self.events, [])


class ServerTests(unittest.TestCase):
    def test_pages_state_and_stream(self):
        clock = FakeClock(300)
        hub = Hub(Dashboard(), "live", clock=clock)
        server = serve(hub, "127.0.0.1", 0, interval_s=0.01)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            hub.dashboard._on_request_end = Mock(side_effect=RuntimeError("bug"))
            feed = hub.start(iter([json.dumps(ev("node", 299, node="a", status="up",
                                                 role="target", layers=[0, 4])),
                                   "garbage", "",
                                   json.dumps(ev("request_end", 299, request=1, tokens=1)),
                                   json.dumps(ev("node", 299.5, node="b", status="up",
                                                 role="target", layers=[4, 8]))]))
            feed.join(2)
            with urllib.request.urlopen(base + "/") as r:
                self.assertIn(b"Elastic Inference", r.read())
                self.assertEqual(r.headers["Cache-Control"], "no-store")
            for asset in ("/app.js", "/style.css"):
                with urllib.request.urlopen(base + asset) as r:
                    self.assertEqual(r.status, 200)
            with urllib.request.urlopen(base + "/api/state") as r:
                state = json.load(r)
            # The line that broke the reducer is counted and later lines still apply.
            self.assertEqual((state["source"], state["invalid"], state["ended"]), ("live", 2, True))
            self.assertEqual([n["id"] for n in state["nodes"]], ["a", "b"])
            with urllib.request.urlopen(base + "/api/stream", timeout=5) as r:
                self.assertEqual(r.headers["Content-Type"], "text/event-stream; charset=utf-8")
                first = r.readline()
            self.assertTrue(first.startswith(b"data: {"))
            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(base + "/../dashboard/server.py")
            self.assertEqual(err.exception.code, 404)
        finally:
            hub.stop.set()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
