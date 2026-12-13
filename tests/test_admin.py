"""People, personal keys, the usage ledger and the admin panel. Stdlib only.

    python3 -m unittest tests.test_admin
"""
import json
import os
import stat
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from gateway import admin
from gateway.audit import AuditLog, verify
from gateway.auth import AuthError, KeyStore, Limits, NotFound, QuotaExceeded, Team, digest
from gateway.ledger import Database, Ledger, day_start
from gateway.membership import Membership, Node, State
from gateway.openai_api import ChatRequest
from gateway.people import People
from gateway.placement import Plan, Stage
from gateway.runner import Runner, RunnerConfig
from gateway.server import make_server
from gateway.service import Caller, Gateway, Settings
from gateway.simulated import SimulatedFactory, WordTokenizer, fallback_spec, office_spec

GiB = 2**30
OFFICE = [("coordinator", "local", 14), ("chiara", "chiara@c.local", 20),
          ("martin", "martin@m.local", 20), ("m5", "u@m5.local", 16)]
SECRET = "texto-secreto-del-prompt"
MAC_SECRET = "secreto-de-esta-mac-0123456789"


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def office():
    m = Membership()
    for node_id, host, gb in OFFICE:
        m.add_static(node_id, host, gb * GiB)
    return m


def wait(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out waiting")


def make_gateway(tmp: Path, *, db=None, keys=None, clock=time.time, step_s=0.0,
                 approve_new_people=True):
    factory = SimulatedFactory(office_spec(), step_s=step_s)
    fallback = SimulatedFactory(fallback_spec())
    fallback.unplugged = factory.unplugged
    membership = office()
    runner = Runner([factory, fallback], membership,
                    RunnerConfig(coordinator="coordinator", step_timeout_s=2))
    keys = keys or KeyStore([Team("ventas", digest("sk-ventas"), tokens_per_day=10_000),
                             Team("oficina", "", tokens_per_day=10_000)])
    settings = Settings(default_max_tokens=20, admin_key_sha256=digest("adm"),
                        agent_token_sha256=digest("join"), track_every_s=0.2,
                        approve_new_people=approve_new_people)
    tmp.mkdir(parents=True, exist_ok=True)
    gateway = Gateway(keys=keys, limits=Limits(), audit=AuditLog(tmp / "audit.jsonl"),
                      runner=runner, membership=membership, tokenizer=WordTokenizer(),
                      settings=settings, db=db or Database(tmp / "office.db"), clock=clock)
    return gateway, factory


def chat(text="hola equipo", **kw):
    return ChatRequest("auto", [{"role": "user", "content": text}], kw.get("max_tokens", 20),
                       False)


class TeamCapTests(unittest.TestCase):
    def test_answer_limit(self):
        self.assertEqual(Team("qr", "", max_tokens=48).answer_limit(512), 48)
        self.assertEqual(Team("qr", "", max_tokens=48).answer_limit(20), 20)
        self.assertEqual(Team("ventas", "").answer_limit(512), 512)
        with self.assertRaises(ValueError):
            Team("qr", "", max_tokens=-1)
        # Older key files have no max_tokens: no cap.
        self.assertEqual(Team.from_dict(dict(name="a", key_sha256="")).max_tokens, 0)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(time.time())
        self.ledger = Ledger(Database(":memory:"), clock=self.clock)

    def answer(self, id, person="ana-1", team="ventas", charged=100, **kw):
        fields = dict(id=id, person=person, team=team, model="qwen72", prompt_tokens=40,
                      completion_tokens=60, charged=charged, status="done", failovers=0,
                      served_by=["coordinator", "chiara"])
        fields.update(kw)
        self.ledger.record_answer(**fields)

    def test_totals_per_person_team_and_day(self):
        self.answer("a1")
        self.answer("a2", person="beto-1", charged=50, status="failed", failovers=1)
        self.answer("a3", person=None, team="legal", charged=7)
        self.answer("a1")  # the same answer twice is counted once
        self.assertEqual(self.ledger.spent_today(team="ventas"), 150)
        self.assertEqual(self.ledger.spent_today(person="ana-1"), 100)
        people = {r["who"]: r for r in self.ledger.usage("person", 1)}
        self.assertEqual(people["beto-1"]["failures"], 1)
        self.assertEqual(people["beto-1"]["failovers"], 1)
        self.assertEqual(people[None]["team"], "legal")
        teams = {r["who"]: r for r in self.ledger.usage("team", 1)}
        self.assertEqual((teams["ventas"]["tokens"], teams["ventas"]["requests"]), (150, 2))
        # Tomorrow, today's spend no longer counts against the quota, but stays in history.
        self.clock.t = day_start(self.clock.t) + 86400 + 3600
        self.assertEqual(self.ledger.spent_today(team="ventas"), 0)
        self.assertEqual(sum(r["tokens"] for r in self.ledger.usage("team", 2)), 157)
        self.assertEqual(self.ledger.usage("team", 1), [])

    def test_mac_contribution_and_time(self):
        self.answer("a1")
        rows = [dict(id="chiara", label="Mac de Chiara", host="c@c.local", online=True,
                     lending=True),
                dict(id="martin", label="Mac de Martín", host="m@m.local", online=True,
                     lending=False),
                dict(id="off", label="Apagada", host="o@o.local", online=False, lending=False)]
        self.ledger.track_nodes(rows, 5.0)
        self.ledger.track_nodes(rows, 5.0)
        got = self.ledger.contribution(1)
        self.assertEqual(got["chiara"], dict(tokens=60, online_s=10.0, lending_s=10.0))
        self.assertEqual(got["martin"]["lending_s"], 0.0)
        self.assertEqual(got["coordinator"]["tokens"], 60)
        self.assertNotIn("off", got)
        self.assertEqual({r["id"] for r in self.ledger.known_nodes()}, {"chiara", "martin"})

    def test_old_files_get_the_new_column(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "office.db"
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE answers (id TEXT PRIMARY KEY, t REAL NOT NULL, person TEXT,"
                         " team TEXT NOT NULL, model TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,"
                         " completion_tokens INTEGER NOT NULL, charged INTEGER NOT NULL,"
                         " status TEXT NOT NULL, failovers INTEGER NOT NULL,"
                         " served_by TEXT NOT NULL)")
            conn.close()
            ledger = Ledger(Database(path))
            ledger.record_answer(id="a", person=None, team="t", model="m", prompt_tokens=1,
                                 completion_tokens=10, charged=11, status="done", failovers=0,
                                 served_by=[], seconds=2.0)
            self.assertEqual(ledger.usage("team", 1)[0]["timed_s"], 2.0)

    def test_file_is_private_and_survives_reopening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "office.db"
            Ledger(Database(path)).record_answer(
                id="a", person=None, team="ventas", model="m", prompt_tokens=1,
                completion_tokens=2, charged=3, status="done", failovers=0, served_by=[])
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            self.assertEqual(Ledger(Database(path)).spent_today(team="ventas"), 3)


class PeopleTests(unittest.TestCase):
    def setUp(self):
        self.people = People(Database(":memory:"))

    def test_keys_are_hashed_and_revocable(self):
        person, key = self.people.add("  Ana   Pérez ", "ventas")
        self.assertEqual(person.name, "Ana Pérez")
        self.assertTrue(person.id.startswith("ana-perez-"))
        self.assertEqual(self.people.by_digest(digest(key)).id, person.id)
        rows = self.people.db.query("SELECT * FROM people")
        self.assertNotIn(key, json.dumps([dict(r) for r in rows]))
        self.people.revoke(person.id)
        with self.assertRaises(AuthError):
            self.people.by_digest(digest(key))
        fresh = self.people.rotate(person.id)
        self.assertEqual(self.people.by_digest(digest(fresh)).id, person.id)
        with self.assertRaises(AuthError):
            self.people.by_digest(digest(key))
        with self.assertRaises(KeyError):
            self.people.revoke("nadie-0000")

    def test_a_mac_owner_waits_for_approval_and_needs_the_mac_secret(self):
        secret = digest("secreto-de-la-mac")
        person = self.people.register_node("Beto", "oficina", "mac-1", secret, approved=False)
        self.assertEqual(person.status, "pending")
        with self.assertRaises(ValueError):
            self.people.register_node("Otro", "oficina", "mac-1", secret, approved=False)
        self.assertIsNone(self.people.deliver(person.id, secret, has_key=False))
        self.people.approve(person.id)
        self.assertIsNone(self.people.deliver(person.id, digest("otra"), has_key=False))
        self.assertIsNone(self.people.deliver(person.id, None, has_key=False))
        key = self.people.deliver(person.id, secret, has_key=True)
        self.assertEqual(self.people.by_digest(digest(key)).status, "active")
        self.assertIsNone(self.people.deliver(person.id, secret, has_key=True))  # only once
        # A reissue: the old key dies; only the same Mac gets the new one.
        self.people.request_reissue(person.id)
        with self.assertRaises(AuthError):
            self.people.by_digest(digest(key))
        fresh = self.people.deliver(person.id, secret, has_key=True)
        self.assertEqual(self.people.by_digest(digest(fresh)).id, person.id)
        # An agent that lost its key proves the secret and gets another.
        again = self.people.deliver(person.id, secret, has_key=False)
        self.assertEqual(self.people.by_digest(digest(again)).id, person.id)
        alone, _ = self.people.add("Sin Mac", "ventas")
        with self.assertRaises(ValueError):
            self.people.request_reissue(alone.id)

    def test_reissue_never_reactivates(self):
        secret = digest("s" * 20)
        person = self.people.register_node("Beto", "oficina", "mac-1", secret, approved=True)
        self.people.revoke(person.id)
        with self.assertRaises(ValueError):
            self.people.request_reissue(person.id)
        self.assertIsNone(self.people.deliver(person.id, secret, has_key=False))
        self.assertEqual(self.people.get(person.id).status, "revoked")
        self.people.approve(person.id)  # reactivating is its own, explicit action
        self.assertIsNotNone(self.people.deliver(person.id, secret, has_key=True))

    def test_names_are_checked(self):
        for bad in ("", "   ", "a" * 65, "Ana\nPérez", 3):
            with self.assertRaises(ValueError):
                self.people.add(bad, "ventas")


class AuditTests(unittest.TestCase):
    def test_two_processes_keep_one_chain(self):
        """The gateway and the `people` command append to the same file at once."""
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            log = AuditLog(path)
            other = subprocess.Popen(
                [sys.executable, "-c", "import sys; from gateway.audit import AuditLog; "
                 "log = AuditLog(sys.argv[1]); [log.record('cli', i=i) for i in range(200)]",
                 str(path)], cwd=Path(__file__).resolve().parents[1])
            threads = [threading.Thread(target=lambda: [log.record("x", i=i) for i in range(100)])
                       for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(other.wait(timeout=60), 0)
            self.assertEqual(verify(path), (True, 500, ""))

    def test_the_panel_check_reads_only_new_lines_and_sees_tampering(self):
        from gateway.audit import AuditCheck
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            clock = Clock(0.0)
            log, check = AuditLog(path), AuditCheck(path, full_every_s=60, clock=clock)
            log.record("a")
            self.assertEqual(check.status(), dict(intact=True, records=1, problem=""))
            log.record("b")
            log.record("c")
            self.assertEqual(check.status()["records"], 3)
            # Appended garbage is caught at once; an edit in place, by the next full pass.
            path.write_text(path.read_text().replace('"b"', '"z"'))
            self.assertTrue(check.status()["intact"])
            clock.t = 61
            self.assertFalse(check.status()["intact"])
            with path.open("a") as f:
                f.write('{"no": "hash"}\n')
            self.assertFalse(check.status()["intact"])


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.gateway, _ = make_gateway(self.path)
        self.gateway.start(warm=False)

    def tearDown(self):
        self.gateway.stop()
        self.tmp.cleanup()

    def run_answer(self, caller):
        session = self.gateway.submit(caller, chat())
        session.finished.wait(5)
        wait(lambda: self.gateway.ledger.recent(50) and any(
            r["id"] == session.id for r in self.gateway.ledger.recent(50)))
        return session

    def test_a_team_cap_shortens_answers_and_the_queue_wait_is_recorded(self):
        gateway, _ = make_gateway(self.path / "cap", step_s=0.01, keys=KeyStore([
            Team("qr", digest("sk-qr"), priority=0, max_tokens=5),
            Team("ventas", digest("sk-ventas"))]))
        gateway.start(warm=False)
        try:
            long = gateway.submit(gateway.caller("Bearer sk-ventas"), chat(max_tokens=40))
            short = gateway.submit(gateway.caller("Bearer sk-qr"), chat(max_tokens=48))
            self.assertEqual((long.max_tokens, short.max_tokens), (40, 5))
            for s in (long, short):
                self.assertTrue(s.finished.wait(10))
            self.assertEqual(len(short.committed), 5)
            # The QR answer waited behind the long one that was already generating.
            self.assertGreater(short.wait_s, 0.05)
            self.assertLess(long.wait_s, short.wait_s)
            wait(lambda: len(gateway.ledger.recent(10)) == 2)
            answers = {a["team"]: a for a in gateway.admin_activity()["answers"]}
            self.assertAlmostEqual(answers["qr"]["wait_s"], short.wait_s, delta=0.1)
            teams = {t["name"]: t for t in gateway.admin_usage(1)["teams"]}
            self.assertAlmostEqual(teams["qr"]["wait_s"], short.wait_s, delta=0.1)
            self.assertEqual(teams["qr"]["max_wait_s"], teams["qr"]["wait_s"])
            audit = (self.path / "cap" / "audit.jsonl").read_text()
            self.assertIn('"max_tokens": 5', audit)
        finally:
            gateway.stop()

    def test_person_and_team_keys(self):
        person, key = self.gateway.people.add("Ana", "ventas")
        caller = self.gateway.caller(f"Bearer {key}")
        self.assertEqual((caller.team.name, caller.person.id), ("ventas", person.id))
        self.assertIsNone(self.gateway.caller("Bearer sk-ventas").person)
        # A person in a team without a team key gets that team's limits anyway.
        _, other = self.gateway.people.add("Beto", "diseño".replace("ñ", "n"))
        self.assertEqual(self.gateway.caller(f"Bearer {other}").team.tokens_per_day, 500_000)
        self.gateway.revoke(person.id)
        with self.assertRaises(AuthError):
            self.gateway.caller(f"Bearer {key}")
        self.assertIn('"admin_revoke"', (self.path / "audit.jsonl").read_text())

    def test_usage_is_per_person_and_rolls_up_to_the_team(self):
        ana, ana_key = self.gateway.people.add("Ana", "ventas")
        beto, beto_key = self.gateway.people.add("Beto", "ventas")
        a = self.run_answer(self.gateway.caller(f"Bearer {ana_key}"))
        self.run_answer(self.gateway.caller(f"Bearer {beto_key}"))
        self.run_answer(self.gateway.caller("Bearer sk-ventas"))
        usage = self.gateway.admin_usage(1)
        people = {r["name"]: r for r in usage["people"]}
        expected = len(a.prompt_ids) + len(a.committed)
        self.assertEqual(people["Ana"]["tokens"], expected)
        self.assertIn("Clave del equipo", people)
        team = next(t for t in usage["teams"] if t["name"] == "ventas")
        self.assertEqual(team["requests"], 3)
        self.assertEqual(team["tokens"], sum(r["tokens"] for r in usage["people"]))
        self.assertEqual(team["tokens_per_day"], 10_000)
        self.assertGreater(team["tok_s"], 0)  # Joaquín asked for speed per team
        self.assertGreater(people["Ana"]["tok_s"], 0)
        self.assertGreater(self.gateway.admin_activity()["answers"][0]["tok_s"], 0)
        answer = self.gateway.admin_activity()["answers"][0]
        self.assertIn(answer["name"], ("Ana", "Beto", None))

    def test_idempotency_keys_are_per_person(self):
        _, ana = self.gateway.people.add("Ana", "ventas")
        _, beto = self.gateway.people.add("Beto", "ventas")
        s1 = self.gateway.submit(self.gateway.caller(f"Bearer {ana}"), chat(), "k1")
        s2 = self.gateway.submit(self.gateway.caller(f"Bearer {beto}"), chat(), "k1")
        self.assertIsNot(s1, s2)
        self.assertIs(self.gateway.submit(self.gateway.caller(f"Bearer {ana}"), chat(), "k1"), s1)

    def test_heartbeat_issues_the_owner_key_once(self):
        beat = dict(node_id="air-1", host="ana@air.local", memory_bytes=8 * GiB, offer="full",
                    label="MacBook Air", owner="Ana Pérez", node_secret=MAC_SECRET,
                    has_key=False)
        first = self.gateway.heartbeat(beat)
        self.assertEqual(first["person_status"], "pending")
        self.assertNotIn("personal_key", first)
        person_id = self.gateway.people.for_node("air-1").id
        self.gateway.approve(person_id)
        key = self.gateway.heartbeat(beat)["personal_key"]
        beat["has_key"] = True
        self.assertNotIn("personal_key", self.gateway.heartbeat(beat))
        caller = self.gateway.caller(f"Bearer {key}")
        self.assertEqual((caller.person.name, caller.team.name), ("Ana Pérez", "oficina"))
        self.assertEqual(self.gateway.people.for_node("air-1").id, caller.person.id)
        # An admin reissues: the old key dies, the next heartbeat brings a new one.
        self.gateway.reissue(caller.person.id)
        with self.assertRaises(AuthError):
            self.gateway.caller(f"Bearer {key}")
        # Someone else with the join token and Ana's node id, but not her Mac's secret.
        thief = dict(beat, host="mallory@evil.local", node_secret="x" * 32, has_key=False)
        self.assertNotIn("personal_key", self.gateway.heartbeat(thief))
        fresh = self.gateway.heartbeat(beat)["personal_key"]
        self.assertEqual(self.gateway.caller(f"Bearer {fresh}").person.id, caller.person.id)
        # A revoked person gets nothing back, whatever the agent reports.
        self.gateway.revoke(caller.person.id)
        self.assertNotIn("personal_key", self.gateway.heartbeat(dict(beat, has_key=False)))
        audit = (self.path / "audit.jsonl").read_text()
        for action in ("person_registered", "admin_approve", "key_delivered", "admin_reissue",
                       "admin_revoke"):
            self.assertIn(f'"{action}"', audit)
        self.assertNotIn(key, audit)
        self.assertNotIn(fresh, audit)

    def test_no_key_without_an_owner_or_a_mac_secret(self):
        beat = dict(node_id="mini", host="x@mini.local", memory_bytes=GiB, offer="full",
                    node_secret=MAC_SECRET)
        self.assertNotIn("person_status", self.gateway.heartbeat(beat))
        self.assertNotIn("person_status", self.gateway.heartbeat(
            dict(beat, node_id="mini-2", owner="Ana", node_secret=None)))
        self.assertIsNone(self.gateway.people.for_node("mini-2"))

    def test_a_bad_owner_name_never_keeps_a_mac_out(self):
        beat = dict(node_id="mini", host="x@mini.local", memory_bytes=GiB, offer="full",
                    node_secret=MAC_SECRET)
        answer = self.gateway.heartbeat(dict(beat, owner="a\x00b"))
        self.assertEqual(answer["state"], "alive")
        self.assertIsNone(self.gateway.people.for_node("mini"))
        long_name = "María de los Ángeles " * 5
        self.gateway.heartbeat(dict(beat, node_id="mini-2", owner=long_name))
        self.assertTrue(self.gateway.people.for_node("mini-2").name.startswith("María"))

    def test_a_join_token_alone_cannot_get_around_a_revocation(self):
        beat = dict(host="ana@air.local", memory_bytes=GiB, offer="full", owner="Ana",
                    node_secret=MAC_SECRET, has_key=False)
        self.gateway.heartbeat(dict(beat, node_id="air-1"))
        ana = self.gateway.people.for_node("air-1")
        self.gateway.approve(ana.id)
        self.assertIn("personal_key", self.gateway.heartbeat(dict(beat, node_id="air-1")))
        self.gateway.revoke(ana.id)
        # She deletes her node id and comes back as a "new Mac": she is only a pending sign-up.
        answer = self.gateway.heartbeat(dict(beat, node_id="air-2", node_secret="n" * 32))
        self.assertEqual(answer["person_status"], "pending")
        self.assertNotIn("personal_key", answer)

    def test_sign_ups_are_capped(self):
        from gateway import service
        for i in range(service.MAX_PENDING + 3):
            self.gateway.heartbeat(dict(node_id=f"m{i}", host=f"u@m{i}.local", memory_bytes=1,
                                        offer="none", owner=f"Persona {i}",
                                        node_secret="s" * 20))
        self.assertEqual(self.gateway.people.pending_count(), service.MAX_PENDING)

    def test_without_approval_the_first_heartbeat_brings_the_key(self):
        gateway, _ = make_gateway(self.path / "otro", approve_new_people=False)
        answer = gateway.heartbeat(dict(node_id="air-1", host="ana@air.local", memory_bytes=GiB,
                                        offer="full", owner="Ana", node_secret=MAC_SECRET,
                                        has_key=False))
        self.assertEqual(gateway.caller(f"Bearer {answer['personal_key']}").person.name, "Ana")

    def test_nodes_view_and_tracked_time(self):
        self.gateway.heartbeat(dict(node_id="air-1", host="ana@air.local", memory_bytes=GiB,
                                    offer="light", owner="Ana", node_secret=MAC_SECRET))
        self.gateway.runner.prepare()
        self.gateway.track_nodes(60.0)
        tracked = time.time()
        nodes = {n["id"]: n for n in self.gateway.admin_nodes()["nodes"]}
        self.assertEqual(nodes["air-1"]["state"], "owner_working")
        self.assertEqual(nodes["air-1"]["owner"]["name"], "Ana")
        self.assertEqual(nodes["m5"]["role"], "drafter")
        self.assertEqual(nodes["m5"]["state"], "lending")
        self.assertEqual(nodes["air-1"]["today"]["online_s"], 60.0)
        self.assertEqual(nodes["air-1"]["memory_gb"], 1.0)  # light: lends for drafting
        self.gateway.membership.mark_gone("air-1", "EOF")
        self.gateway.membership.mark_gone("martin", "EOF")
        nodes = {n["id"]: n for n in self.gateway.admin_nodes()["nodes"]}
        self.assertEqual((nodes["air-1"]["state"], nodes["air-1"]["memory_gb"]), ("offline", 0.0))
        # A configured Mac that is down was last seen when the ledger last tracked it up.
        self.assertLessEqual(nodes["martin"]["last_seen"], tracked)
        self.assertGreater(nodes["chiara"]["last_seen"], tracked)  # alive: seen now
        self.assertEqual(nodes["coordinator"]["state"], "lending")
        self.gateway.revive("air-1")
        with self.assertRaises(NotFound):
            self.gateway.revive("nadie")
        self.assertIn('"admin_revive"', (self.path / "audit.jsonl").read_text())


class RestartTests(unittest.TestCase):
    def test_a_restart_keeps_todays_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            keys = KeyStore([Team("ventas", digest("sk-ventas"), tokens_per_day=10)])
            gateway, _ = make_gateway(tmp, keys=keys)
            gateway.start(warm=False)
            session = gateway.submit(gateway.caller("Bearer sk-ventas"), chat())
            session.finished.wait(5)
            wait(lambda: gateway.ledger.spent_today(team="ventas") >= 10)
            gateway.stop()
            again, _ = make_gateway(tmp, keys=keys)  # a new process, same files
            with self.assertRaises(QuotaExceeded):
                again.submit(again.caller("Bearer sk-ventas"), chat())
            self.assertEqual(len(again.admin_usage(1)["people"]), 1)


class ViewTests(unittest.TestCase):
    def node(self, **kw):
        fields = dict(id="n", host="u@n.local", label="N", memory_bytes=GiB)
        fields.update(kw)
        return Node(**fields)

    def test_fleet_states(self):
        self.assertEqual(admin.fleet_state(None, "standby"), "offline")
        self.assertEqual(admin.fleet_state(self.node(state=State.GONE), "stage"), "offline")
        self.assertEqual(admin.fleet_state(self.node(state=State.SUSPECT), "stage"), "suspect")
        self.assertEqual(admin.fleet_state(self.node(offer="light"), "drafter"), "lending")
        self.assertEqual(admin.fleet_state(self.node(offer="light"), "standby"), "owner_working")
        self.assertEqual(admin.fleet_state(self.node(state=State.DRAINING, offer="none"),
                                           "standby"), "owner_working")
        self.assertEqual(admin.fleet_state(self.node(), "standby"), "idle")

    def test_roles_and_known_offline_macs(self):
        plan = Plan(model="m", stages=(Stage("a", "local", 0, 10), Stage("b", "u@b", 10, 20)),
                    drafter="c", drafter_host="u@c", generation=1, reason="x")
        self.assertEqual(admin.role_of("b", plan), dict(role="stage", layers=[10, 20]))
        self.assertEqual(admin.role_of("c", plan)["role"], "drafter")
        rows = admin.nodes_view([self.node(id="b", static=False, last_seen=95.0)],
                                [dict(id="old", label="Vieja", last_seen=1.0)], plan, {}, {}, {},
                                now_wall=1000.0, now_mono=100.0)
        self.assertEqual([r["id"] for r in rows], ["b", "old"])
        self.assertEqual(rows[0]["last_seen"], 995.0)
        self.assertEqual(rows[1]["state"], "offline")


class AdminHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.gateway, self.factory = make_gateway(self.path, step_s=0.005)
        self.gateway.start()
        self.server = make_server(self.gateway, "127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.gateway.stop()
        self.tmp.cleanup()

    def call(self, path, body=None, key="adm", method=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data,
                                     method=method or ("POST" if data is not None else "GET"))
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, resp.read().decode(), dict(resp.headers)
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode(), dict(err.headers)

    def test_admin_endpoints_need_the_admin_key(self):
        _, key = self.gateway.people.add("Ana", "ventas")
        for path in ("/api/admin/people", "/api/admin/usage?days=7", "/api/admin/nodes",
                     "/api/admin/activity"):
            for bad in (None, "sk-ventas", key, "join"):
                self.assertEqual(self.call(path, key=bad)[0], 401, (path, bad))
            self.assertEqual(self.call(path)[0], 200, path)
        for path in ("/api/admin/people/ana-0000/revoke", "/api/admin/nodes/m5/revive"):
            self.assertEqual(self.call(path, {}, key=key)[0], 401)
        self.assertEqual(self.call("/api/admin/usage?days=abc")[0], 400)
        self.assertEqual(self.call("/api/admin/usage?days=0")[0], 400)
        self.assertEqual(self.call("/api/admin/nope")[0], 404)

    def test_panel_shows_usage_but_never_prompt_text(self):
        person, key = self.gateway.people.add("Ana", "ventas")
        body = {"model": "auto", "messages": [{"role": "user", "content": SECRET}]}
        status, answer, _ = self.call("/v1/chat/completions", body, key=key)
        self.assertEqual(status, 200, answer)
        wait(lambda: self.gateway.ledger.spent_today(person=person.id) > 0)
        self.gateway.track_nodes(5.0)
        everything = ""
        for path in ("/api/admin/people", "/api/admin/usage?days=30", "/api/admin/nodes",
                     "/api/admin/activity", "/api/admin/state"):
            status, text, headers = self.call(path)
            self.assertEqual(status, 200)
            self.assertEqual(headers["Cache-Control"], "no-store")
            everything += text
        self.assertNotIn(SECRET, everything)
        reply = json.loads(answer)["choices"][0]["message"]["content"]
        self.assertNotIn(reply, everything)
        people = json.loads(self.call("/api/admin/people")[1])["people"]
        self.assertGreater(people[0]["tokens_today"], 0)
        self.assertNotIn("key_sha256", json.dumps(people))
        self.assertNotIn(SECRET, (self.path / "audit.jsonl").read_text())
        rows = self.gateway.ledger.db.query("SELECT * FROM answers")
        self.assertNotIn(SECRET, json.dumps([dict(r) for r in rows]))

    def test_actions_are_audited(self):
        person, key = self.gateway.people.add("Ana", "ventas")
        status, body, _ = self.call(f"/api/admin/people/{person.id}/revoke", {})
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["person"]["revoked"] is not None, True)
        self.assertEqual(self.call("/v1/models", key=key)[0], 401)
        self.assertEqual(self.call("/api/admin/people/nadie-0000/revoke", {})[0], 404)
        self.assertEqual(self.call(f"/api/admin/people/{person.id}/reissue", {})[0], 400)
        self.assertEqual(self.call("/api/admin/nodes/m5/revive", {})[0], 200)
        self.assertEqual(self.call("/api/admin/nodes/nadie/revive", {})[0], 404)
        audit = (self.path / "audit.jsonl").read_text()
        self.assertIn('"admin_revoke"', audit)
        self.assertIn('"admin_revive"', audit)
        self.assertTrue(verify(self.path / "audit.jsonl")[0])

    def test_simulated_unplug_is_audited(self):
        self.server.RequestHandlerClass.simulator = self.factory
        status, body, _ = self.call("/api/admin/simulate", {"unplug": "martin"})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.call("/api/admin/simulate", {"plug": "martin"})[0], 200)
        audit = (self.path / "audit.jsonl").read_text()
        self.assertIn('"change": "unplug"', audit)
        self.assertIn('"change": "plug"', audit)

    def test_panel_page_is_served_with_a_strict_policy(self):
        for path, kind in (("/admin", "text/html"), ("/admin/app.js", "text/javascript"),
                           ("/admin/style.css", "text/css")):
            status, text, headers = self.call(path, key=None)
            self.assertEqual(status, 200, path)
            self.assertTrue(headers["Content-Type"].startswith(kind))
            self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertNotIn("innerHTML", self.call("/admin/app.js", key=None)[1])
        self.assertEqual(self.call("/admin/../server.py", key=None)[0], 404)

    def test_agent_gets_a_key_and_uses_it(self):
        beat = dict(node_id="air-1", host="ana@air.local", memory_bytes=8 * GiB, offer="full",
                    owner="Ana", node_secret=MAC_SECRET, has_key=False)
        status, body, _ = self.call("/v1/agent/heartbeat", beat, key="join")
        self.assertEqual((status, json.loads(body)["person_status"]), (200, "pending"), body)
        person = json.loads(self.call("/api/admin/people")[1])["people"][0]
        self.assertEqual(self.call(f"/api/admin/people/{person['id']}/approve", {},
                                   key="join")[0], 401)
        self.assertEqual(self.call(f"/api/admin/people/{person['id']}/approve", {})[0], 200)
        key = json.loads(self.call("/v1/agent/heartbeat", beat, key="join")[1])["personal_key"]
        self.assertEqual(self.call("/v1/models", key=key)[0], 200)
        nodes = json.loads(self.call("/api/admin/nodes")[1])["nodes"]
        self.assertEqual(next(n for n in nodes if n["id"] == "air-1")["owner"]["name"], "Ana")


if __name__ == "__main__":
    unittest.main()
