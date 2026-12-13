"""Node agent: macOS output parsers, the owner policy and the heartbeat loop.

    python3 -m unittest tests.test_nodeagent
"""
import json
import unittest
from pathlib import Path

from nodeagent import probes
from nodeagent.__main__ import run
from nodeagent.client import Unreachable
from nodeagent.policy import OwnerPolicy, Rules
from nodeagent.probes import Reading

GiB = 2**30

IOREG = '''    | |   "HIDIdleTime" = 412345678901
    | |   "HIDParameters" = {"HIDClickTime"=500000000}'''
BATT_AC = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=1234)	87%; charged; 0:00 remaining present: true"""
BATT_DC = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=1234)	54%; discharging; 3:10 remaining present: true"""
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            400000.
Pages inactive:                           20000.
Pages speculative:                         5000.
Pages throttled:                              0."""
THERM_OK = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded"""
THERM_HOT = """CPU Power notify
	CPU_Scheduler_Limit 	= 100
	CPU_Available_CPUs 	= 12
	CPU_Speed_Limit 	= 70"""


class ParserTests(unittest.TestCase):
    def test_idle(self):
        self.assertAlmostEqual(probes.parse_idle(IOREG), 412.345678901)
        self.assertIsNone(probes.parse_idle("nothing"))
        self.assertIsNone(probes.parse_idle(None))

    def test_battery(self):
        self.assertEqual(probes.parse_battery(BATT_AC), (True, 87))
        self.assertEqual(probes.parse_battery(BATT_DC), (False, 54))
        self.assertEqual(probes.parse_battery("Now drawing from 'AC Power'"), (True, None))
        self.assertEqual(probes.parse_battery(None), (None, None))

    def test_vm_stat(self):
        self.assertEqual(probes.parse_vm_stat(VM_STAT), (10000 + 20000 + 5000) * 16384)
        self.assertIsNone(probes.parse_vm_stat("garbage"))

    def test_thermal(self):
        self.assertFalse(probes.parse_thermal(THERM_OK))
        self.assertTrue(probes.parse_thermal(THERM_HOT))
        self.assertIsNone(probes.parse_thermal(None))


def reading(**kw):
    base = dict(idle_s=600.0, on_ac=True, battery_pct=90, total_bytes=24 * GiB,
                available_bytes=10 * GiB, throttled=False, load=0.1)
    base.update(kw)
    return Reading(**base)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class PolicyTests(unittest.TestCase):
    def test_owner_away_lends_most_ram(self):
        d = OwnerPolicy().decide(reading())
        self.assertEqual(d.offer, "full")
        self.assertEqual(d.memory_bytes, int(24 * GiB * 0.7))

    def test_owner_working_lends_only_free_memory(self):
        d = OwnerPolicy().decide(reading(idle_s=12))
        self.assertEqual(d.offer, "light")
        self.assertEqual(d.memory_bytes, int(10 * GiB * 0.8))

    def test_blockers(self):
        for kw in (dict(on_ac=False), dict(throttled=True), dict(idle_s=5, load=2.0),
                   dict(total_bytes=None)):
            self.assertEqual(OwnerPolicy().decide(reading(**kw)).offer, "none", kw)
        # Busy because it is serving, with nobody at the keyboard, is fine.
        self.assertEqual(OwnerPolicy().decide(reading(load=2.0)).offer, "full")
        rules = Rules(allow_battery=True, min_battery_pct=50)
        self.assertEqual(OwnerPolicy(rules).decide(reading(on_ac=False, battery_pct=80)).offer,
                         "full")
        self.assertEqual(OwnerPolicy(rules).decide(reading(on_ac=False, battery_pct=20)).offer,
                         "none")

    def test_debounce_after_a_blocker(self):
        clock = Clock()
        policy = OwnerPolicy(Rules(resume_debounce_s=30), clock=clock)
        self.assertEqual(policy.decide(reading(on_ac=False)).offer, "none")
        clock.t = 10
        self.assertEqual(policy.decide(reading()).offer, "none")
        clock.t = 31
        self.assertEqual(policy.decide(reading()).offer, "full")


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.reports = []

    def heartbeat(self, report):
        self.reports.append(report)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class LoopTests(unittest.TestCase):
    def test_heartbeat_loop_and_backoff(self):
        import urllib.error
        client = FakeClient([urllib.error.URLError("no route"), urllib.error.URLError("x"),
                             {"role": "stage", "layers": [21, 54], "heartbeat_s": 2}])
        sleeps = []

        def sleep(s):
            sleeps.append(s)
            if len(sleeps) == 3:
                raise StopIteration

        with self.assertRaises(StopIteration):
            run(client, OwnerPolicy(), "mac-1", "Mac de Ana", sleep=sleep, read=reading)
        self.assertEqual(sleeps, [2.0, 4.0, 2.0])
        report = client.reports[-1]
        self.assertEqual(report["node_id"], "mac-1")
        self.assertEqual(report["offer"], "full")
        self.assertIn("@", report["host"])

    def test_once(self):
        client = FakeClient([{"role": "standby"}])
        run(client, OwnerPolicy(), "m", "m", once=True, read=reading, sleep=None)
        self.assertEqual(len(client.reports), 1)

    def test_rejected_token_stops(self):
        import io
        import urllib.error
        err = urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO())
        with self.assertRaises(PermissionError):
            run(FakeClient([err]), OwnerPolicy(), "m", "m", once=True, read=reading)

    def test_unreachable_is_typed(self):
        from nodeagent.client import send
        import urllib.error
        with self.assertRaises(Unreachable):
            send(FakeClient([urllib.error.URLError("down")]), {})


class KeyTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from nodeagent.__main__ import Config
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name) / "config.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_config_merges_and_stays_private(self):
        import os
        import stat
        self.config.update(gateway="http://g", join_token="join-x")
        self.config.update(personal_key="sk-office-abc")
        self.assertEqual(self.config.load(), {"gateway": "http://g", "join_token": "join-x",
                                              "personal_key": "sk-office-abc"})
        self.assertEqual(stat.S_IMODE(os.stat(self.config.path).st_mode), 0o600)

    def test_heartbeat_names_the_owner_and_stores_the_key(self):
        from nodeagent.proxy import Credentials
        credentials = Credentials(self.config)
        client = FakeClient([{"role": "standby", "person_status": "pending"},
                             {"role": "standby", "personal_key": "sk-office-new"}])
        for _ in range(2):
            run(client, OwnerPolicy(), "m", "m", once=True, read=reading, owner="Ana Pérez",
                credentials=credentials)
        first, second = client.reports
        self.assertEqual(first["owner"], "Ana Pérez")
        self.assertFalse(first["has_key"])
        # The Mac's secret is made once, kept, and sent every time.
        self.assertGreaterEqual(len(first["node_secret"]), 32)
        self.assertEqual(first["node_secret"], second["node_secret"])
        self.assertEqual(credentials.key, "sk-office-new")
        third = FakeClient([{"role": "standby"}])
        run(third, OwnerPolicy(), "m", "m", once=True, read=reading, credentials=credentials)
        self.assertTrue(third.reports[0]["has_key"])

    def test_a_key_that_cannot_be_saved_is_not_a_rejected_token(self):
        from nodeagent.proxy import Credentials

        class Broken(Credentials):
            def save(self, key):
                raise PermissionError("config.json es de root")

        sleeps = []

        def sleep(s):
            sleeps.append(s)
            raise StopIteration

        client = FakeClient([{"role": "standby", "personal_key": "k", "heartbeat_s": 2}])
        with self.assertRaises(StopIteration):
            run(client, OwnerPolicy(), "m", "m", read=reading, sleep=sleep,
                credentials=Broken(self.config))
        self.assertEqual(sleeps, [2.0])  # the normal interval, not the 600 s penalty

    def test_unreadable_config_is_never_overwritten(self):
        self.config.path.write_text("{roto")
        self.assertEqual(self.config.load(), {})
        with self.assertRaises(ValueError):
            self.config.update(personal_key="x")
        self.assertEqual(self.config.path.read_text(), "{roto")

    def test_once_fails_when_the_gateway_does_not_answer(self):
        import io
        import urllib.error
        for err in (urllib.error.URLError("down"),
                    urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO())):
            with self.assertRaises(Unreachable):
                run(FakeClient([err]), OwnerPolicy(), "m", "m", once=True, read=reading)


class ProxyTests(unittest.TestCase):
    """The employee's local endpoint, against a fake gateway."""

    def setUp(self):
        import tempfile
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from nodeagent import proxy
        from nodeagent.__main__ import Config

        seen = self.seen = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization"), None))
                self._reply(200, b'{"data": []}', "application/json")

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append((self.path, self.headers.get("Authorization"), body))
                if json.loads(body).get("stream"):
                    self._reply(200, b"data: {}\n\ndata: [DONE]\n\n", "text/event-stream")
                else:
                    self._reply(429, b'{"error": {"message": "cupo"}}', "application/json",
                                {"Retry-After": "7"})

            def _reply(self, status, body, kind, headers=None):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name) / "config.json")
        self.credentials = proxy.Credentials(self.config)
        self.local = proxy.serve(f"http://127.0.0.1:{self.upstream.server_address[1]}",
                                 self.credentials, port=0)
        self.base = f"http://127.0.0.1:{self.local.server_address[1]}"

    def tearDown(self):
        self.local.shutdown()
        self.local.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()
        self.tmp.cleanup()

    def call(self, path, body=None, headers=None):
        import urllib.error
        import urllib.request
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer cualquiera",
                                              **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode(), dict(resp.headers)
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode(), dict(err.headers)

    def test_without_a_key_it_says_so(self):
        status, body, _ = self.call("/v1/models")
        self.assertEqual(status, 503)
        self.assertIn("clave personal", body)
        self.assertEqual(self.seen, [])

    def test_forwards_with_the_personal_key_and_streams(self):
        self.config.update(personal_key="sk-office-ana")
        self.assertEqual(self.call("/v1/models")[0], 200)
        status, body, headers = self.call("/v1/chat/completions", {"stream": True})
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/event-stream")
        self.assertTrue(body.endswith("data: [DONE]\n\n"))
        status, body, headers = self.call("/v1/chat/completions", {"stream": False})
        self.assertEqual((status, headers.get("Retry-After")), (429, "7"))
        self.assertEqual({auth for _, auth, _ in self.seen}, {"Bearer sk-office-ana"})

    def test_web_pages_cannot_use_it(self):
        self.config.update(personal_key="sk-office-ana")
        self.assertEqual(self.call("/v1/chat/completions", {},
                                   {"Origin": "https://malo.example"})[0], 403)
        self.assertEqual(self.call("/health", headers={"Origin": "https://malo.example"})[0], 403)
        # DNS rebinding: the page's own name points at 127.0.0.1, so Host is not ours.
        self.assertEqual(self.call("/v1/models", headers={"Host": "malo.example:80"})[0], 403)
        self.assertEqual(self.call("/health", headers={"Host": "malo.example"})[0], 403)
        self.assertEqual(self.call("/health")[0], 200)
        self.assertEqual(self.call("/v1/chat/completions", {},
                                   {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.seen, [])


if __name__ == "__main__":
    unittest.main()
