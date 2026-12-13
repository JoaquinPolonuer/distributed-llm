"""The pilot's already loaded pipeline behind the runner. Stdlib only: no MLX.

    python3 -m unittest tests.test_resident
"""
import subprocess
import time
import unittest
from types import SimpleNamespace

from gateway.membership import State
from gateway.placement import place
from gateway.resident import ResidentFactory
from gateway.runner import Runner, RunnerConfig
from gateway.sessions import Status
from gateway.simulated import SimulatedFactory, WordTokenizer, fallback_spec, next_token, office_spec
from tests.test_gateway import office, reference, session


class FakeProcess:
    """The part of Popen the factory uses."""

    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("worker", timeout)
        return self.returncode

    def kill(self):
        self.returncode = -9


class FakeDecode:
    """elastic.speculative.decode on the simulated model: one token per step.

    `fail_at` = (step, node): at that step the node's worker dies and the
    pipe read fails, the way a Mac that drops looks from the coordinator.
    """

    def __init__(self, workers, fail_at=None, error=EOFError):
        self.workers = workers
        self.fail_at = fail_at
        self.error = error
        self.calls = []

    def __call__(self, target, draft, prompt, eos, limit, k, *, mode, trace, on_step):
        self.calls.append(dict(draft=draft, k=k, mode=mode, prefix=list(prompt), limit=limit))
        seq = list(prompt)
        for step in range(limit):
            if self.fail_at and len(self.calls) == 1 and step == self.fail_at[0]:
                if self.fail_at[1]:
                    self.workers[self.fail_at[1]].kill()
                raise self.error("Se desconectó la etapa")
            token = next_token(seq, WordTokenizer.vocab, 0)
            seq.append(token)
            on_step({"step": step}, [token], [token], [])
            if token in eos:
                return


def resident_office(fail_at=None, error=EOFError):
    """The 4-Mac office with the plan the planner makes, loaded as the pilot would."""
    membership = office()
    spec = office_spec()
    plan = place(spec, membership.nodes(), "coordinator")
    workers = {s.node: FakeProcess() for s in plan.stages[1:]}
    workers[plan.drafter] = FakeProcess()
    target = SimpleNamespace(stages=[SimpleNamespace()] + [
        SimpleNamespace(process=workers[s.node]) for s in plan.stages[1:]])
    draft = SimpleNamespace(process=workers[plan.drafter])
    decode = FakeDecode(workers, fail_at, error)
    factory = ResidentFactory(spec, target, draft, drafter=plan.drafter, decode=decode,
                              stages=[(s.node, s.start, s.stop) for s in plan.stages])
    fallback = SimulatedFactory(fallback_spec())
    runner = Runner([factory, fallback], membership, RunnerConfig(coordinator="coordinator"))
    return runner, factory, decode, workers, plan


class ResidentTests(unittest.TestCase):
    def test_prime_once_on_the_pilot_thread_and_recover_from_failure(self):
        runner, factory, _, _, _ = resident_office()
        calls = []

        def run_on(fn):
            calls.append("run_on")
            return fn()

        factory.run_on = run_on
        factory.target.prime_public_prefix = lambda: calls.append("prime")
        runner.warmup()
        runner.prepare()
        self.assertEqual(calls, ["run_on", "prime"])

        def failed_prime():
            raise EOFError("interrupted warmup")

        factory.target.prime_public_prefix = failed_prime
        with self.assertRaises(EOFError):
            runner.warmup()
        self.assertIsNone(runner.engine)
        self.assertTrue(factory.aborted)
        self.assertEqual(runner.prepare().plan.model, "qwen32-sim")

    def test_serves_the_loaded_pipeline_with_its_drafter(self):
        runner, factory, decode, _, plan = resident_office()
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        # Committed once per verified token: the runner's commit is the only one.
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        self.assertEqual(decode.calls[0]["draft"], factory.draft)
        self.assertEqual((decode.calls[0]["k"], decode.calls[0]["mode"]), (4, "branches"))
        self.assertEqual(s.served_by, plan.nodes)
        runner.run(session())
        self.assertEqual(len(decode.calls), 2)  # same engine, nothing reloaded

    def test_a_stage_mac_drops_and_the_answer_finishes_on_the_fallback(self):
        runner, _, decode, workers, plan = resident_office(fail_at=(7, "martin"))
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        self.assertEqual(len(s.failovers), 1)
        self.assertEqual((s.failovers[0].lost, s.failovers[0].at_token), (("martin",), 7))
        # The 72B can't be served without Martín's loaded stage: the fallback continues.
        self.assertEqual([m for m, _ in s.models_used], ["qwen72-sim", "qwen32-sim"])
        self.assertEqual(s.models_used[1][1], 7)
        self.assertEqual(runner.membership.get("martin").state, State.GONE)
        self.assertEqual(len(decode.calls), 1)

    def test_the_drafter_drops_and_the_72b_goes_on_alone(self):
        runner, factory, decode, _, plan = resident_office(fail_at=(5, plan_drafter()))
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        self.assertEqual(s.failovers[0].lost, (plan.drafter,))
        self.assertEqual([m for m, _ in s.models_used], ["qwen72-sim"])
        resumed = decode.calls[1]
        self.assertEqual((resumed["draft"], resumed["k"], resumed["mode"]), (None, 0, "serial"))
        # Resumed from prompt + committed with the budget that was left.
        self.assertEqual(resumed["prefix"], s.prompt_ids + s.committed[:5])
        self.assertEqual(resumed["limit"], 35)

    def test_a_dead_worker_found_when_building_is_a_lost_mac(self):
        runner, _, _, workers, _ = resident_office()
        workers["chiara"].kill()
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual([m for m, _ in s.models_used], ["qwen32-sim"])
        self.assertEqual(runner.membership.get("chiara").state, State.GONE)

    def test_a_bug_with_every_worker_alive_is_not_a_failover(self):
        runner, _, _, _, _ = resident_office(fail_at=(3, None), error=ValueError)
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.FAILED)
        self.assertFalse(s.failovers)
        self.assertTrue(all(n.state is State.ALIVE for n in runner.membership.nodes()))

    def test_another_layout_moves_down_the_chain(self):
        runner, factory, decode, _, _ = resident_office()
        factory.stages = [("coordinator", 0, 10), *factory.stages[1:]]
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual([m for m, _ in s.models_used], ["qwen32-sim"])
        self.assertFalse(decode.calls)
        self.assertTrue(all(n.state is State.ALIVE for n in runner.membership.nodes()))

    def test_a_silent_stage_is_blamed_alone_after_the_watchdog_kills_everything(self):
        membership = office()
        spec = office_spec()
        plan = place(spec, membership.nodes(), "coordinator")
        workers = {s.node: FakeProcess() for s in plan.stages[1:]}
        workers[plan.drafter] = FakeProcess()

        def hangs_until_killed(target, draft, prompt, eos, limit, k, *, mode, trace, on_step):
            # Martín's Mac lost Wi-Fi: no answer and no EOF, until abort() kills the workers.
            while workers["martin"].returncode is None:
                time.sleep(0.01)
            raise EOFError("Se desconectó la etapa")

        factory = ResidentFactory(
            spec, SimpleNamespace(stages=[SimpleNamespace()] + [
                SimpleNamespace(process=workers[s.node]) for s in plan.stages[1:]]),
            SimpleNamespace(process=workers[plan.drafter]), drafter=plan.drafter,
            stages=[(s.node, s.start, s.stop) for s in plan.stages],
            decode=hangs_until_killed, probe=lambda node: node.id != "martin")
        runner = Runner([factory, SimulatedFactory(fallback_spec())], membership,
                        RunnerConfig(coordinator="coordinator", first_step_timeout_s=0.3,
                                     step_timeout_s=0.3))
        s = session()
        runner.run(s)
        self.assertEqual(s.status, Status.DONE, s.error)
        self.assertEqual(s.committed, reference(s.prompt_ids, 40))
        self.assertEqual(s.failovers[0].lost, ("martin",))
        self.assertTrue(all(p.returncode is not None for p in workers.values()))
        states = {n.id: n.state for n in runner.membership.nodes()}
        self.assertEqual(states.pop("martin"), State.GONE)
        self.assertTrue(all(state is State.ALIVE for state in states.values()), states)
        self.assertEqual([m for m, _ in s.models_used], ["qwen72-sim", "qwen32-sim"])

    def test_the_watchdog_abort_kills_the_resident_workers(self):
        runner, factory, _, workers, _ = resident_office()
        engine = runner.prepare()
        engine.abort()
        self.assertTrue(all(p.returncode is not None for p in workers.values()))
        self.assertEqual(set(factory.exited()), set(workers))

    def test_every_loaded_stage_needs_a_mac(self):
        with self.assertRaises(ValueError):
            ResidentFactory(office_spec(), SimpleNamespace(stages=[1, 2]), None,
                            stages=[("coordinator", 0, 80)], decode=lambda *a, **k: None)


def plan_drafter():
    return place(office_spec(), office().nodes(), "coordinator").drafter


if __name__ == "__main__":
    unittest.main()
