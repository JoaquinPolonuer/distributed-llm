import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from elastic.adaptive import Policy, adaptive_decode, configure, layer_order
from elastic.checkpoint import prepare
from elastic.cluster import worker
from elastic.model import loaded_stage
from elastic.speculative import Dedicated, Pipeline, decode
from elastic.ssd_report import summarize
from tests import test_speculative


class TestAdaptive(unittest.TestCase):
    def test_comparison_modes_and_legacy_reports(self):
        base = dict(prompt_hash="x", ids=[1, 2], k=4, trial=0, events=[], decode_s=1,
                    total_s=2, hits=0, ready_hits=0, opportunities=0, steps=[])
        old = [dict(base, mode=m) for m in ("greedy", "serial", "one", "branches")]
        self.assertEqual(set(summarize(old)), {"serial", "one", "branches"})
        modes = ["branches", "adaptive"]
        rows = [dict(base, mode=m, modes=modes, repeats=1) for m in ("greedy", *modes)]
        self.assertEqual(set(summarize(rows)), set(modes))
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize([dict(row, repeats=2) for row in rows])

    def test_routes(self):
        self.assertEqual(layer_order(6, 1, 4), [0, 3, 4, 5, 4, 5])
        self.assertEqual(layer_order(6, 4, 0), [0, 1, 0, 1, 2, 3])
        for bad in [(0, 0), (1, 2), (-1, 1), (0, 5)]:
            with self.assertRaises(ValueError):
                layer_order(6, *bad)

    def test_streaming_and_route_changes(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            test_speculative.VerifyTests().tiny(root/"model", 23)
            path = prepare(root/"model", 1, cache=root/"parts")[2][0]
            target = Pipeline([stack.enter_context(loaded_stage(path))])
            draft = Dedicated(stack.enter_context(worker("local", path, 0, 128, True, "draft")))
            prompt = [i % 256 for i in range(266)]
            truth = decode(target, None, prompt, set(), 24, 0)["ids"]
            for policy in [Policy(), Policy(0, 2, 3, 2), Policy(2, 0, 2, 1), Policy()]:
                order = configure(draft, policy)
                self.assertEqual(order, layer_order(4, policy.omit, policy.repeat))
                for limit in (1, 2, 3, 9, 24):
                    row = adaptive_decode(target, draft, prompt, set(), limit, policy)
                    self.assertEqual(row["ids"], truth[:limit])
                    self.assertEqual(sum(s["emitted"] for s in row["steps"]), limit-1)
                eos = {truth[5]}
                row = adaptive_decode(target, draft, prompt, eos, 24, policy)
                self.assertEqual(row["ids"], truth[:truth.index(truth[5])+1])
            # Force an outstanding draft across more than one target step.
            from elastic import adaptive
            import threading
            gate = threading.Event()
            stream, forward = adaptive.read_branches, target.forward
            def delayed(*args):
                if not gate.wait(3):
                    raise AssertionError("El verificador se bloqueó")
                return stream(*args)
            def observe(ids, pos, **kwargs):
                if pos > len(prompt) and len(ids) == 1:
                    gate.set()
                return forward(ids, pos, **kwargs)
            with patch.object(adaptive, "read_branches", delayed), patch.object(target, "forward", observe):
                row = adaptive_decode(target, draft, prompt, set(), 24, Policy())
                self.assertEqual(row["ids"], truth)
                self.assertTrue(any(s["fallback"] for s in row["steps"]))
            # Old RPCs still work after the asynchronous pipe is drained.
            self.assertEqual(decode(target, draft, prompt, set(), 24, 4, mode="branches")["ids"], truth)
            for k in (1, 4, 8):
                emitted, prefill, intervals = [], [], []

                def observe_step(step, candidates, committed, events):
                    emitted.extend(committed)
                    bucket = prefill if step.get("phase") == "prefill" else intervals
                    bucket.extend(events)

                row = decode(target, draft, prompt, set(), 24, k, mode="adaptive",
                             trace=True, on_step=observe_step)
                self.assertEqual(row["ids"], truth)
                self.assertEqual(emitted, truth)
                self.assertTrue(any(kind == "target" for _, kind, *_ in prefill))
                self.assertEqual(len(intervals), len(row["events"]))
                self.assertTrue(any(kind == "ahead" for _, kind, *_ in intervals))
                self.assertTrue(all(0 <= a <= b <= row["decode_s"]
                                    for _, _, a, b in row["events"]))
                meta = dict(prompt_hash="x", modes=["adaptive"], repeats=1, ids=truth)
                row.update(mode="adaptive", k=k, trial=0, ready_hits=0, hits=0,
                           opportunities=0, **meta)
                stats = summarize([dict(meta, mode="greedy"), row])
                self.assertGreater(stats["adaptive"]["tps"], 0)
