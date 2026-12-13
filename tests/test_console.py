"""Gateway console events, read back by the stage dashboard. Stdlib only.

    python3 -m unittest tests.test_console
"""
import tempfile
import unittest
from pathlib import Path

from dashboard.events import parse
from dashboard.state import Dashboard
from gateway.console import Console
from gateway.membership import Membership
from gateway.runner import Runner, RunnerConfig
from gateway.sessions import Session, Status, TextAssembler
from gateway.simulated import SimulatedFactory, WordTokenizer, office_spec

GiB = 2**30


class ConsoleTests(unittest.TestCase):
    def test_failover_reaches_the_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.jsonl"
            tok = WordTokenizer()
            console = Console(path, tok.decode, coordinator="coordinator", show_text=True)
            membership = Membership()
            membership.subscribe(console.node_changed)
            for node_id, gb in [("coordinator", 14), ("chiara", 20), ("martin", 20), ("m5", 16)]:
                membership.add_static(node_id, "local" if node_id == "coordinator" else
                                      f"u@{node_id}.local", gb * GiB, node_id.title())
            factory = SimulatedFactory(office_spec())
            runner = Runner([factory], membership, RunnerConfig(coordinator="coordinator"),
                            console=console)
            engine = runner.prepare()
            real = engine.generate

            def generate(prefix, limit, eos, on_step):
                def hook(*args):
                    on_step(*args)
                    factory.unplug("martin")
                return real(prefix, limit, eos, hook)

            engine.generate = generate
            s = Session(team="ventas", priority=0, model="auto", prompt_ids=[1, 2, 3],
                        max_tokens=30, eos_ids=tok.eos_ids, assembler=TextAssembler(tok.decode),
                        preview="¿Cuánto vendimos?")
            runner.run(s)
            console.close()
            self.assertEqual(s.status, Status.DONE, s.error)

            dash = Dashboard()
            for line in path.read_text().splitlines():
                event = parse(line)
                if event:
                    dash.apply(event)
            snap = dash.snapshot(dash.last_event_t)
            self.assertEqual(snap["invalid"], 0)
            self.assertEqual(len(snap["failovers"]), 1)
            self.assertEqual(snap["failovers"][0]["lost"], ["martin"])
            nodes = {n["id"]: n for n in snap["nodes"]}
            self.assertEqual(nodes["martin"]["status"], "down")
            self.assertEqual(nodes["m5"]["role"], "target")  # the drafter took the layers
            self.assertEqual(snap["plan"]["reason"], "repair: martin")
            self.assertEqual(snap["request"]["team"], "ventas")
            self.assertEqual(snap["request"]["prompt"], "¿Cuánto vendimos?")
            self.assertTrue(any(e.get("kind") == "failover" for e in snap["log"]))
            self.assertEqual(snap["coverage"]["holes"], [])
            self.assertEqual(snap["coverage"]["loading"], 0)
            self.assertEqual(nodes["m5"]["status"], "up")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_text_is_masked_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.jsonl"
            tok = WordTokenizer()
            console = Console(path, tok.decode, coordinator="coordinator")
            membership = Membership()
            membership.subscribe(console.node_changed)
            for node_id, gb in [("coordinator", 14), ("chiara", 20), ("martin", 20), ("m5", 16)]:
                membership.add_static(node_id, "local" if node_id == "coordinator" else
                                      f"u@{node_id}.local", gb * GiB)
            runner = Runner([SimulatedFactory(office_spec())], membership,
                            RunnerConfig(coordinator="coordinator"), console=console)
            s = Session(team="ventas", priority=0, model="auto", prompt_ids=[1, 2, 3],
                        max_tokens=30, eos_ids=tok.eos_ids, assembler=TextAssembler(tok.decode),
                        preview="secreto de la empresa")
            runner.run(s)
            console.close()
            self.assertEqual(s.status, Status.DONE, s.error)
            log = path.read_text()
            self.assertNotIn("secreto", log)
            self.assertGreater(len(s.text), 20)
            self.assertNotIn(s.text[:20], log)
            self.assertIn("·", log)  # the pace still shows


if __name__ == "__main__":
    unittest.main()
