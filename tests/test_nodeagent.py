"""Node agent: macOS output parsers, the owner policy and the heartbeat loop.

    python3 -m unittest tests.test_nodeagent
"""
import unittest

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


if __name__ == "__main__":
    unittest.main()
