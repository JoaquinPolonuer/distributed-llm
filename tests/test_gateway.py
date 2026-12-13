"""Gateway logic on simulated Macs. Stdlib only: runs without MLX.

    python3 -m unittest tests.test_gateway
"""
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from gateway import openai_api as api
from gateway.audit import AuditLog, verify
from gateway.auth import AuthError, KeyStore, Limits, QuotaExceeded, Team, digest
from gateway.engine import StageLost
from gateway.membership import Membership, State
from gateway.placement import ModelSpec, _water_fill, capacity, place
from gateway.runner import Runner, RunnerConfig, Watchdog
from gateway.scheduler import FairQueue, QueueFull
from gateway.server import make_server
from gateway.service import Gateway, Settings
from gateway.sessions import Session, SessionStore, Status, TextAssembler
from gateway.simulated import (SimulatedFactory, WordTokenizer, fallback_spec, next_token,
                               office_spec)

GiB = 2**30
OFFICE = [("coordinator", "local", 14), ("chiara", "chiara@c.local", 20),
          ("martin", "martin@m.local", 20), ("m5", "u@m5.local", 16)]


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def office(clock=None):
    m = Membership(clock=clock) if clock else Membership()
    for node_id, host, gb in OFFICE:
        m.add_static(node_id, host, gb * GiB)
    return m


def team(name="ventas", key="sk-test", **kw):
    return Team(name, digest(key), **kw)


def session(tokens=40, prompt=(1, 5, 9, 2)):
    tok = WordTokenizer()
    return Session(team="ventas", priority=1, model="qwen72-sim", prompt_ids=list(prompt),
                   max_tokens=tokens, eos_ids=tok.eos_ids, assembler=TextAssembler(tok.decode))


def reference(prompt, limit):
    seq, out = list(prompt), []
    while len(out) < limit:
        t = next_token(seq, WordTokenizer.vocab, 0)
        out.append(t)
        seq.append(t)
        if t == 0:
            break
    return out


class AuthTests(unittest.TestCase):
    def test_authenticate(self):
        store = KeyStore([team("ventas", "sk-a"), team("legal", "sk-b")])
        self.assertEqual(store.authenticate("Bearer sk-b").name, "legal")
        for bad in (None, "", "sk-a", "Bearer nope", "Basic sk-a"):
            with self.assertRaises(AuthError):
                store.authenticate(bad)

    def test_keys_round_trip_store_only_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teams.json"
            KeyStore([]).with_team(team("ventas", "sk-secret", models=("qwen72",))).save(path)
            self.assertNotIn("sk-secret", path.read_text())
            loaded = KeyStore.load(path)
            self.assertEqual(loaded.authenticate("Bearer sk-secret").models, ("qwen72",))
            self.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")

    def test_invalid_team(self):
        for name in ("", "Ventas", "a b", "x" * 33):
            with self.assertRaises(ValueError):
                team(name)
        with self.assertRaises(ValueError):
            KeyStore([team("a", "k1"), team("a", "k2")])

    def test_rate_limit_and_quota(self):
        wall, mono = FakeClock(86400 * 10), FakeClock(0)
        limits = Limits(clock=wall, monotonic=mono)
        t = team(requests_per_minute=2, tokens_per_day=100)
        limits.admit(t, 0)
        limits.admit(t, 0)
        with self.assertRaises(QuotaExceeded) as ctx:
            limits.admit(t, 0)
        self.assertGreaterEqual(ctx.exception.retry_after, 1)
        mono.t = 61
        limits.admit(t, 0)
        mono.t = 200
        with self.assertRaises(QuotaExceeded) as ctx:
            limits.admit(t, 150)  # today's spend comes from the ledger
        self.assertLessEqual(ctx.exception.retry_after, 86400 + 3600)
        limits.admit(t, 99)
        self.assertEqual(limits.requests_last_minute(), {"ventas": 1})


class AuditTests(unittest.TestCase):
    def test_chain_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            log = AuditLog(path)
            for i in range(3):
                log.record("answer", team="ventas", tokens=i)
            # A new instance continues the same chain.
            AuditLog(path).record("answer", team="legal", tokens=9)
            self.assertEqual(verify(path), (True, 4, ""))
            lines = path.read_text().splitlines()
            lines[1] = lines[1].replace('"tokens": 1', '"tokens": 7')
            path.write_text("\n".join(lines) + "\n")
            ok, _, problem = verify(path)
            self.assertFalse(ok)
            self.assertIn("línea 2", problem)
            path.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
            self.assertFalse(verify(path)[0])


class PlacementTests(unittest.TestCase):
    spec = office_spec()

    def test_initial_plan_uses_fewest_macs_and_drafts_on_the_spare(self):
        plan = place(self.spec, office().nodes(), "coordinator")
        self.assertEqual([s.node for s in plan.stages], ["coordinator", "chiara", "martin"])
        self.assertEqual(plan.stages[0].start, 0)
        self.assertEqual(plan.stages[-1].stop, 80)
        for a, b in zip(plan.stages, plan.stages[1:]):
            self.assertEqual(a.stop, b.start)
        self.assertEqual(plan.drafter, "m5")
        nodes = {n.id: n for n in office().nodes()}
        for s in plan.stages:
            self.assertLessEqual(s.size, capacity(nodes[s.node], self.spec, first=s.start == 0))

    def test_stable_when_nothing_changed(self):
        m = office()
        plan = place(self.spec, m.nodes(), "coordinator")
        self.assertIs(place(self.spec, m.nodes(), "coordinator", plan), plan)

    def test_repair_gives_lost_range_to_drafter(self):
        m = office()
        plan = place(self.spec, m.nodes(), "coordinator")
        m.mark_gone("martin")
        repaired = place(self.spec, m.nodes(), "coordinator", plan)
        self.assertTrue(repaired.reason.startswith("repair"))
        self.assertEqual(repaired.stages[-1].node, "m5")
        self.assertEqual(repaired.stages[0], plan.stages[0])  # the coordinator keeps its layers
        self.assertNotIn("coordinator", repaired.moved)
        self.assertIsNone(repaired.drafter)
        self.assertEqual(repaired.generation, plan.generation + 1)
        self.assertEqual(sum(repaired.sizes), 80)

    def test_infeasible_returns_none_and_fallback_fits(self):
        m = office()
        m.mark_gone("martin")
        m.mark_gone("chiara")
        self.assertIsNone(place(self.spec, m.nodes(), "coordinator"))
        self.assertIsNotNone(place(fallback_spec(), m.nodes(), "coordinator"))

    def test_light_offer_only_drafts(self):
        m = office()
        m.heartbeat("martin", host="martin@m.local", memory_bytes=20 * GiB, offer="light")
        plan = place(self.spec, m.nodes(), "coordinator")
        self.assertNotIn("martin", [s.node for s in plan.stages])
        self.assertEqual(plan.drafter, "martin")

    def test_owner_back_on_a_stage_holder_gives_the_layers_back(self):
        m = office()
        plan = place(self.spec, m.nodes(), "coordinator")
        self.assertIn("chiara", [s.node for s in plan.stages])
        m.heartbeat("chiara", host="chiara@c.local", memory_bytes=2 * GiB, offer="light")
        moved = place(self.spec, m.nodes(), "coordinator", plan)
        self.assertNotIn("chiara", [s.node for s in moved.stages])
        self.assertEqual(sum(moved.sizes), 80)

    def test_short_heartbeat_gap_keeps_the_plan(self):
        clock = FakeClock(0)
        m = office(clock)
        m.heartbeat("chiara", host="chiara@c.local", memory_bytes=20 * GiB, offer="full")
        plan = place(self.spec, m.nodes(), "coordinator")
        clock.t = 7
        m.tick()
        self.assertEqual(m.get("chiara").state, State.SUSPECT)
        self.assertIs(place(self.spec, m.nodes(), "coordinator", plan), plan)

    def test_coordinator_required(self):
        m = office()
        m.mark_gone("coordinator")
        self.assertIsNone(place(self.spec, m.nodes(), "coordinator"))

    def test_water_fill(self):
        for total, caps in [(80, [18, 34, 34]), (10, [1, 100]), (7, [3, 3, 3]), (5, [5])]:
            sizes = _water_fill(total, caps)
            self.assertEqual(sum(sizes), total)
            self.assertTrue(all(0 <= s <= c for s, c in zip(sizes, caps)))

    def test_spec_validation(self):
        with self.assertRaises(ValueError):
            ModelSpec("x", layers=0, layer_bytes=1)


class MembershipTests(unittest.TestCase):
    def test_heartbeat_ages_to_suspect_then_gone(self):
        clock = FakeClock(0)
        m = Membership(suspect_after_s=6, gone_after_s=30, clock=clock)
        seen = []
        m.subscribe(lambda node, prev: seen.append((node.id, node.state)))
        m.heartbeat("air", host="a@air.local", memory_bytes=8 * GiB, offer="full")
        clock.t = 7
        m.tick()
        self.assertEqual(m.get("air").state, State.SUSPECT)
        clock.t = 8
        m.heartbeat("air", host="a@air.local", memory_bytes=8 * GiB, offer="full")
        self.assertEqual(m.get("air").state, State.ALIVE)
        clock.t = 40
        m.tick()
        self.assertEqual(m.get("air").state, State.GONE)
        self.assertEqual([s for _, s in seen],
                         [State.ALIVE, State.SUSPECT, State.ALIVE, State.GONE])

    def test_owner_back_means_draining(self):
        m = Membership()
        m.heartbeat("air", host="a@air.local", memory_bytes=GiB, offer="none")
        self.assertEqual(m.get("air").state, State.DRAINING)
        self.assertFalse(m.get("air").schedulable)

    def test_static_nodes_never_time_out(self):
        clock = FakeClock(0)
        m = Membership(clock=clock)
        m.add_static("mac", "u@mac.local", GiB)
        clock.t = 1e6
        m.tick()
        self.assertEqual(m.get("mac").state, State.ALIVE)
        m.mark_gone("mac", "EOF")
        self.assertEqual(m.get("mac").state, State.GONE)
        m.revive("mac")
        self.assertEqual(m.get("mac").state, State.ALIVE)

    def test_an_agent_takes_over_a_static_node_only_with_its_host(self):
        m = Membership()
        m.add_static("mac", "u@mac.local", GiB)
        with self.assertRaises(ValueError):
            m.heartbeat("mac", host="evil@other.local", memory_bytes=GiB, offer="full")
        self.assertTrue(m.get("mac").static)
        node = m.heartbeat("mac", host="u@mac.local", memory_bytes=2 * GiB, offer="full")
        self.assertFalse(node.static)
        self.assertEqual(node.memory_bytes, 2 * GiB)

    def test_failed_mac_waits_before_heartbeats_revive_it(self):
        clock = FakeClock(0)
        m = Membership(retry_after_s=60, clock=clock)
        beat = dict(host="a@air.local", memory_bytes=8 * GiB, offer="full")
        m.heartbeat("air", **beat)
        m.mark_gone("air", "no se pudo cargar")
        clock.t = 2
        m.heartbeat("air", **beat)
        self.assertEqual(m.get("air").state, State.GONE)
        self.assertEqual(m.get("air").info["reason"], "no se pudo cargar")
        clock.t = 61
        m.heartbeat("air", **beat)
        self.assertEqual(m.get("air").state, State.ALIVE)
        m.mark_gone("air")
        m.revive("air")  # an operator may skip the wait
        m.heartbeat("air", **beat)
        self.assertEqual(m.get("air").state, State.ALIVE)

    def test_listeners_run_outside_the_lock(self):
        m = Membership()
        held = []
        m.subscribe(lambda node, prev: held.append(m._lock._is_owned()))
        m.add_static("mac", "u@mac.local", GiB)
        m.mark_gone("mac")
        self.assertEqual(held, [False, False])


class SessionTests(unittest.TestCase):
    def test_commit_stops_at_eos_and_budget(self):
        s = session(tokens=5)
        s.commit([97, 98])
        s.commit([99, 0, 100])
        self.assertEqual(s.committed, [97, 98, 99, 0])
        self.assertTrue(s.complete)
        s2 = session(tokens=3)
        s2.commit([97, 98, 99, 100])
        self.assertEqual(s2.committed, [97, 98, 99])

    def test_assembler_holds_split_characters(self):
        data = "ñandú".encode()
        asm = TextAssembler(lambda ids: bytes(ids).decode("utf-8", errors="replace"))
        pieces = [asm.add([b]) for b in data]
        self.assertEqual("".join(pieces), "ñandú")
        self.assertEqual(pieces[0], "")

    def test_attach_replays_text_once(self):
        s = session()
        s.commit([97, 98, 99, 100, 101])
        first = s.attach()
        s.commit([102])
        again = s.attach()
        texts = []
        while not again.empty():
            texts.append(again.get().text)
        self.assertEqual("".join(texts), s.text)
        self.assertFalse(first.empty())  # the earlier client keeps receiving too

    def test_every_attached_client_sees_the_end(self):
        s = session()
        first, second = s.attach(), s.attach()
        s.commit([97])
        s.finish(Status.DONE, reason="stop")
        for q in (first, second):
            kinds = [q.get_nowait().kind for _ in range(q.qsize())]
            self.assertEqual(kinds, ["text", "done"])
        late = s.attach()
        self.assertEqual([late.get_nowait().kind for _ in range(late.qsize())], ["text", "done"])

    def test_discard_frees_the_idempotency_key(self):
        store = SessionStore()
        s = session()
        store.add(s, "k")
        store.discard(s)
        self.assertIsNone(store.get_idempotent("ventas", "k"))
        self.assertTrue(store.add(session(), "k")[1])

    def test_idempotency(self):
        store = SessionStore(keep=2)
        a, created = store.add(session(), "k1")
        b, created_again = store.add(session(), "k1")
        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertIs(a, b)
        store.add(session())
        store.add(session())
        self.assertIsNone(store.get(a.id))
        self.assertIsNone(store.get_idempotent("ventas", "k1"))


def make_runner(primary=None, fallback=None, membership=None, **cfg):
    primary = primary or SimulatedFactory(office_spec())
    chain = [primary]
    if fallback is not None:
        fallback.unplugged = primary.unplugged
        chain.append(fallback)
    config = RunnerConfig(coordinator="coordinator", **cfg)
    return Runner(chain, membership or office(), config), primary


class RunnerTests(unittest.TestCase):
    def run_session(self, runner, s=None):
        s = s or session()
        runner.run(s)
        return s

    def test_answer_without_failures(self):
        runner, factory = make_runner()
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        self.assertEqual(s.served_by, {"coordinator", "chiara", "martin", "m5"})
        self.assertEqual(len(factory.builds), 1)
        self.run_session(runner)
        self.assertEqual(len(factory.builds), 1)  # the engine stays loaded between answers

    def test_failover_resumes_with_identical_answer(self):
        runner, factory = make_runner()
        s = session()
        original = runner.prepare()
        calls = []

        def unplug_martin(step, *_):
            calls.append(1)
            if len(calls) == 3:
                factory.unplug("martin")

        original.generate = _hooked(original.generate, unplug_martin)
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        self.assertEqual(len(s.failovers), 1)
        f = s.failovers[0]
        self.assertEqual(f.lost, ("martin",))
        self.assertGreater(f.at_token, 0)
        self.assertIn("m5:", f.plan)
        self.assertEqual(runner.membership.get("martin").state, State.GONE)
        self.assertEqual(runner.plan.stages[-1].node, "m5")

    def test_falls_back_to_smaller_model_then_returns(self):
        runner, factory = make_runner(fallback=SimulatedFactory(fallback_spec()))
        runner.prepare()
        factory.unplug("martin")
        factory.unplug("chiara")
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual([m for m, _ in s.models_used], ["qwen72-sim", "qwen32-sim"])
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        # Both Macs come back: the next answer uses the 72B again.
        for node in ("martin", "chiara"):
            factory.plug(node)
            runner.membership.revive(node)
        s2 = self.run_session(runner)
        self.assertEqual([m for m, _ in s2.models_used], ["qwen72-sim"])

    def test_no_capacity_fails_cleanly(self):
        runner, factory = make_runner()
        for node in ("chiara", "martin"):
            runner.membership.mark_gone(node)
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.FAILED)
        self.assertIn("Ningún modelo", s.error)

    def test_watchdog_aborts_a_silent_stage(self):
        runner, factory = make_runner(step_timeout_s=0.2, first_step_timeout_s=0.2)
        engine = runner.prepare()
        hung = threading.Event()

        def generate(prefix, limit, eos, on_step):
            hung.set()
            # A Mac that went silent: block until the watchdog aborts us.
            while not engine._aborted.is_set():
                time.sleep(0.01)
            factory.unplug("martin")  # the probe will find it unreachable
            raise StageLost("aborted")

        engine.generate = generate
        s = self.run_session(runner)
        self.assertTrue(hung.is_set())
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.failovers[0].lost, ("martin",))

    def test_watchdog_blames_only_the_unreachable_mac(self):
        # After an abort every worker is dead, so the error names them all;
        # only the Mac that does not answer a probe may be marked gone.
        runner, factory = make_runner(step_timeout_s=0.2, first_step_timeout_s=0.2)
        engine = runner.prepare()
        real = engine.generate

        def generate(prefix, limit, eos, on_step):
            factory.unplug("martin")
            while not engine._aborted.is_set():
                time.sleep(0.01)
            return real(prefix, limit, eos, on_step)

        engine.generate = generate
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.failovers[0].lost, ("martin",))
        for node in ("chiara", "m5"):
            self.assertEqual(runner.membership.get(node).state, State.ALIVE)

    def test_session_only_runs_on_allowed_models(self):
        runner, _ = make_runner(fallback=SimulatedFactory(fallback_spec()))
        s = session()
        s.allowed = ("qwen32-sim",)
        self.run_session(runner, s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual([m for m, _ in s.models_used], ["qwen32-sim"])
        self.assertEqual(s.served_model, "qwen32-sim")

    def test_idle_refresh_gives_layers_back(self):
        runner, factory = make_runner()
        runner.prepare()
        runner.membership.heartbeat("martin", host="martin@m.local", memory_bytes=GiB,
                                    offer="light")
        runner.refresh()
        self.assertNotIn("martin", [s.node for s in runner.plan.stages])
        builds = len(factory.builds)
        runner.refresh()  # nothing changed: no reload
        self.assertEqual(len(factory.builds), builds)

    def test_a_bug_is_not_a_failover(self):
        runner, factory = make_runner()
        engine = runner.prepare()

        def broken(*a, **k):
            raise ValueError("posición incorrecta")

        engine.generate = broken
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.FAILED)
        self.assertEqual(s.failovers, [])
        self.assertEqual(len(factory.builds), 1)
        # The pipeline may be out of step: the next answer gets a fresh engine.
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(len(factory.builds), 2)
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))

    def test_cancel(self):
        runner, factory = make_runner()
        s = session()
        s.cancelled.set()
        runner.run(s)
        self.assertEqual(s.status, Status.CANCELLED)

    def test_too_many_failovers(self):
        runner, factory = make_runner(max_failovers=1)
        engine = runner.prepare()

        def always_fail(*a, **k):
            raise StageLost("flaky")

        factory.build = _wrap_build(factory.build, always_fail)
        engine.generate = always_fail
        s = self.run_session(runner)
        self.assertEqual(s.status, Status.FAILED)


def _hooked(generate, hook):
    def wrapper(prefix, limit, eos, on_step):
        def observed(step, candidates, committed, events):
            on_step(step, candidates, committed, events)
            hook(step, candidates, committed, events)
        return generate(prefix, limit, eos, observed)
    return wrapper


def _wrap_build(build, generate):
    def wrapper(plan, previous=None):
        engine = build(plan, previous)
        engine.generate = generate
        return engine
    return wrapper


class WatchdogTests(unittest.TestCase):
    def test_pet_keeps_alive_and_silence_expires(self):
        fired = threading.Event()
        with Watchdog(0.3, 0.3, fired.set) as dog:
            for _ in range(4):
                time.sleep(0.1)
                dog.pet()
            self.assertFalse(fired.is_set())
            self.assertTrue(fired.wait(2))
        self.assertTrue(dog.expired)


class QueueTests(unittest.TestCase):
    def mk(self, team_name, priority):
        s = session()
        s.team, s.priority = team_name, priority
        return s

    def test_priority_then_round_robin(self):
        q = FairQueue()
        order = [self.mk("ventas", 1), self.mk("ventas", 1), self.mk("ventas", 1),
                 self.mk("legal", 1), self.mk("ceo", 0)]
        for s in order:
            q.put(s)
        got = [q.get(0).team for _ in order]
        self.assertEqual(got, ["ceo", "ventas", "legal", "ventas", "ventas"])
        self.assertIsNone(q.get(0.01))

    def test_capacity(self):
        q = FairQueue(capacity=1)
        q.put(session())
        with self.assertRaises(QueueFull):
            q.put(session())


class OpenAIShapeTests(unittest.TestCase):
    def test_parse(self):
        r = api.parse_chat({"model": "auto", "messages": [
            {"role": "system", "content": "Sé breve"},
            {"role": "user", "content": [{"type": "text", "text": "Hola"}]}],
            "max_tokens": 5000, "temperature": 0.7}, default_max_tokens=10, max_tokens_limit=100)
        self.assertEqual(r.max_tokens, 100)
        self.assertEqual(r.messages[1]["content"], "Hola")
        self.assertEqual(r.preview, "Hola")
        r = api.parse_chat({"model": "auto", "max_tokens": None, "n": None, "stream": None,
                            "messages": [{"role": "developer", "content": "Sé breve"},
                                         {"role": "user", "content": "Hola"}]},
                           default_max_tokens=10, max_tokens_limit=100)
        self.assertEqual((r.max_tokens, r.stream), (10, False))
        self.assertEqual(r.messages[0]["role"], "system")
        bad = [None, {}, {"model": "m"}, {"model": "m", "messages": []},
               {"model": "m", "messages": [{"role": "tool", "content": "x"}]},
               {"model": "m", "messages": [{"role": "user", "content": "x"}], "n": 2},
               {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
               {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": "yes"}]
        for body in bad:
            with self.assertRaises(api.BadRequest):
                api.parse_chat(body, default_max_tokens=10, max_tokens_limit=100)


class ServerTests(unittest.TestCase):
    """The whole gateway over HTTP, on simulated Macs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        self.factory = SimulatedFactory(office_spec(), step_s=0.01)
        fallback = SimulatedFactory(fallback_spec())
        fallback.unplugged = self.factory.unplugged
        membership = office()
        runner = Runner([self.factory, fallback], membership,
                        RunnerConfig(coordinator="coordinator", step_timeout_s=2))
        keys = KeyStore([team("ventas", "sk-ventas", priority=0),
                         team("legal", "sk-legal", requests_per_minute=1),
                         team("becas", "sk-becas", models=("qwen32-sim",))])
        settings = Settings(default_max_tokens=120, admin_key_sha256=digest("adm"),
                            agent_token_sha256=digest("join"))
        self.audit_path = tmp / "audit.jsonl"
        self.gateway = Gateway(keys=keys, limits=Limits(), audit=AuditLog(self.audit_path),
                               runner=runner, membership=membership, tokenizer=WordTokenizer(),
                               settings=settings)
        self.gateway.start()
        self.server = make_server(self.gateway, "127.0.0.1", 0, simulator=self.factory)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.gateway.stop()
        self.tmp.cleanup()

    def call(self, path, body=None, key="sk-ventas", headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method="POST" if data else "GET")
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, resp.read().decode(), dict(resp.headers)
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode(), dict(err.headers)

    def chat(self, **kw):
        return {"model": "auto", "messages": [{"role": "user", "content": "hola equipo"}], **kw}

    def test_models_and_auth(self):
        status, body, _ = self.call("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in json.loads(body)["data"]],
                         ["auto", "qwen72-sim", "qwen32-sim"])
        self.assertEqual(self.call("/v1/models", key="nope")[0], 401)
        self.assertEqual(self.call("/v1/models", key=None)[0], 401)
        self.assertEqual(self.call("/health", key=None)[0], 200)
        self.assertEqual(self.call("/api/admin/state")[0], 401)
        status, body, _ = self.call("/api/admin/state", key="adm")
        self.assertEqual(json.loads(body)["plan"]["drafter"], "m5")

    def test_non_streaming_answer_and_audit(self):
        status, body, _ = self.call("/v1/chat/completions", self.chat())
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertEqual(data["object"], "chat.completion")
        self.assertTrue(data["choices"][0]["message"]["content"])
        self.assertEqual(data["usage"]["completion_tokens"] + data["usage"]["prompt_tokens"],
                         data["usage"]["total_tokens"])
        self.assertEqual(data["office"]["team"], "ventas")
        _wait(lambda: verify(self.audit_path)[1] == 2)
        self.assertTrue(verify(self.audit_path)[0])
        self.assertNotIn("hola", self.audit_path.read_text())  # no prompt text in the audit

    def test_stream_survives_unplugging_a_mac(self):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps(self.chat(stream=True)).encode())
        req.add_header("Authorization", "Bearer sk-ventas")
        req.add_header("Content-Type", "application/json")
        events, comments = [], []
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.assertEqual(resp.headers["Content-Type"], "text/event-stream")
            for raw in resp:
                line = raw.decode().strip()
                if line.startswith(":"):
                    comments.append(line)
                elif line.startswith("data: "):
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    events.append(json.loads(payload))
                    if len(events) == 3:
                        self.factory.unplug("martin")
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
        final = events[-1]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(final["office"]["failovers"]), 1)
        self.assertEqual(final["office"]["failovers"][0]["lost"], ["martin"])
        self.assertIn(": recovering", comments)
        # Same text as an uninterrupted run of the deterministic model.
        tok = WordTokenizer()
        prompt = tok.encode_chat(self.chat()["messages"])
        ids = [t for t in reference(prompt, 120) if t != 0]
        self.assertEqual(text, tok.decode(ids))

    def test_rate_limit(self):
        self.assertEqual(self.call("/v1/chat/completions", self.chat(), key="sk-legal")[0], 200)
        status, _, headers = self.call("/v1/chat/completions", self.chat(), key="sk-legal")
        self.assertEqual(status, 429)
        self.assertIn("Retry-After", headers)

    def test_bad_requests(self):
        self.assertEqual(self.call("/v1/chat/completions", {"model": "auto"})[0], 400)
        self.assertEqual(self.call("/v1/chat/completions", self.chat(model="gpt-4"))[0], 403)
        self.assertEqual(self.call("/nope")[0], 404)

    def test_idempotent_retry_reattaches(self):
        headers = {"Idempotency-Key": "abc"}
        s1, b1, _ = self.call("/v1/chat/completions", self.chat(), headers=headers)
        s2, b2, _ = self.call("/v1/chat/completions", self.chat(), headers=headers)
        self.assertEqual((s1, s2), (200, 200))
        self.assertEqual(json.loads(b1)["id"], json.loads(b2)["id"])
        self.assertEqual(json.loads(b1)["choices"], json.loads(b2)["choices"])

    def test_installer_and_agent_archive(self):
        import io
        import tarfile
        status, script, _ = self.call("/install.sh", key=None)
        self.assertEqual(status, 200)
        port = self.server.server_address[1]
        self.assertIn(f'GATEWAY="${{OFFICE_AI_GATEWAY:-http://127.0.0.1:{port}}}"', script)
        self.assertNotIn("join-", script)
        with urllib.request.urlopen(self.base + "/agent.tar.gz") as resp:
            names = tarfile.open(fileobj=io.BytesIO(resp.read())).getnames()
        self.assertIn("nodeagent/__main__.py", names)
        self.assertTrue(all(n.startswith("nodeagent/") for n in names))

    def test_agent_heartbeat(self):
        beat = dict(node_id="air", host="ana@air.local", memory_bytes=8 * GiB, offer="full",
                    label="MacBook Air de Ana")
        self.assertEqual(self.call("/v1/agent/heartbeat", beat, key="sk-ventas")[0], 401)
        status, body, _ = self.call("/v1/agent/heartbeat", beat, key="join")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["role"], "standby")
        self.assertEqual(self.gateway.membership.get("air").label, "MacBook Air de Ana")
        status, body, _ = self.call("/v1/agent/heartbeat", dict(beat, offer="nope"), key="join")
        self.assertEqual(status, 400)
        _, body, _ = self.call("/v1/agent/heartbeat",
                               dict(beat, node_id="m5", host="u@m5.local"), key="join")
        self.assertEqual(json.loads(body)["role"], "drafter")
        self.assertEqual(self.call("/v1/agent/heartbeat", dict(beat, host="ana@air2.local"),
                                   key="join")[0], 200)
        _wait(lambda: "node_host_changed" in self.audit_path.read_text())

    def test_heartbeat_cannot_take_over_configured_macs(self):
        beat = dict(memory_bytes=1, offer="full")
        for bad in (dict(node_id="coordinator", host="local"),
                    dict(node_id="coordinator", host="x@evil.local"),
                    dict(node_id="chiara", host="x@evil.local"),
                    dict(node_id="nueva", host="local")):
            status, body, _ = self.call("/v1/agent/heartbeat", {**beat, **bad}, key="join")
            self.assertEqual(status, 400, (bad, body))
        self.assertTrue(self.gateway.membership.get("coordinator").static)
        self.assertEqual(self.gateway.membership.get("chiara").host, "chiara@c.local")
        self.assertIsNone(self.gateway.membership.get("nueva"))

    def test_heartbeat_rejects_hosts_that_are_not_ssh_destinations(self):
        beat = dict(node_id="air", host="ana@air.local", memory_bytes=8 * GiB, offer="full")
        for bad in (dict(host="-oProxyCommand=touch /tmp/x"), dict(host="a b"),
                    dict(memory_bytes=2**45), dict(memory_bytes=True), dict(node_id="a/b")):
            status, body, _ = self.call("/v1/agent/heartbeat", {**beat, **bad}, key="join")
            self.assertEqual(status, 400, (bad, body))
        self.assertIsNone(self.gateway.membership.get("air"))

    def test_team_limited_to_a_model_is_served_by_it(self):
        status, body, _ = self.call("/v1/chat/completions", self.chat(), key="sk-becas")
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertEqual(data["model"], "qwen32-sim")
        self.assertEqual([m["model"] for m in data["office"]["models"]], ["qwen32-sim"])
        self.assertEqual(self.call("/v1/chat/completions", self.chat(model="qwen72-sim"),
                                   key="sk-becas")[0], 403)

    def test_queue_full_retry_with_the_same_key_is_a_new_request(self):
        headers = {"Idempotency-Key": "lleno"}
        self.gateway.scheduler.queue.capacity = 0
        self.assertEqual(self.call("/v1/chat/completions", self.chat(), headers=headers)[0], 503)
        self.gateway.scheduler.queue.capacity = 64
        status, body, _ = self.call("/v1/chat/completions", self.chat(), headers=headers)
        self.assertEqual(status, 200, body)

    def test_failed_answer_is_free_and_its_key_can_be_retried(self):
        headers = {"Idempotency-Key": "sin-macs"}
        for node in ("chiara", "martin", "m5"):
            self.gateway.membership.mark_gone(node)
        status, body, _ = self.call("/v1/chat/completions", self.chat(), headers=headers)
        self.assertEqual(status, 503, body)
        _wait(lambda: "answer" in self.audit_path.read_text())
        self.assertEqual(self.gateway.ledger.spent_today(team="ventas"), 0)
        for node in ("chiara", "martin", "m5"):
            self.gateway.membership.revive(node)
        status, body, _ = self.call("/v1/chat/completions", self.chat(), headers=headers)
        self.assertEqual(status, 200, body)
        _wait(lambda: self.gateway.ledger.spent_today(team="ventas") > 0)

    def test_error_replies_close_the_connection(self):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(self.chat()),
                     headers={"Authorization": "Bearer wrong", "Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        self.assertEqual((resp.status, resp.getheader("Connection")), (401, "close"))
        conn.request("GET", "/health")  # http.client reconnects; the stale body is never parsed
        self.assertEqual(conn.getresponse().status, 200)
        conn.close()

    def test_two_streams_with_the_same_key_both_finish(self):
        headers = {"Idempotency-Key": "doble"}
        results = []

        def stream():
            req = urllib.request.Request(self.base + "/v1/chat/completions",
                                         data=json.dumps(self.chat(stream=True)).encode())
            req.add_header("Authorization", "Bearer sk-ventas")
            req.add_header("Content-Type", "application/json")
            for k, v in headers.items():
                req.add_header(k, v)
            with urllib.request.urlopen(req, timeout=20) as resp:
                lines = [raw.decode().strip() for raw in resp]
            results.append("data: [DONE]" in lines)

        threads = [threading.Thread(target=stream) for _ in range(2)]
        threads[0].start()
        time.sleep(0.2)
        threads[1].start()
        for t in threads:
            t.join(30)
        self.assertEqual(results, [True, True])


def _wait(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out waiting")


if __name__ == "__main__":
    unittest.main()
