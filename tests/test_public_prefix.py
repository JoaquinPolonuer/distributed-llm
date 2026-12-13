"""Exercise public prompt reuse against a fresh greedy Qwen prefill."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from elastic.checkpoint import prepare
from elastic.cluster import worker
from elastic.model import Stage
from elastic.speculative import Dedicated, Pipeline, decode
from elastic.wire import CHUNK
from tests import test_speculative


class PublicPrefixTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = root / "model"
        self.cache = root / "cache"
        test_speculative.VerifyTests().tiny(self.model, 23)
        self.full = prepare(self.model, 1, cache=self.cache)[2][0]
        self.prefix = list(range(24))

    def test_opt_in_change_disable_and_reset(self):
        target = Pipeline([Stage(self.full)])
        prompt = self.prefix + [60, 61]

        def check(ids, reused):
            target.forward(ids, 0)
            self.assertEqual(target.reused_prefix_tokens, reused)

        check(prompt, 0)
        check(prompt, 0)
        configured = self.prefix.copy()
        target.set_public_prefix(configured)
        configured[-1] = 255  # Updating the caller's list must not change the cache key.
        check(prompt, 0)
        check(prompt, len(self.prefix))
        # Even a one-token difference at the end of the template rules out a hit.
        check(configured + [62], 0)
        check(prompt, 0)
        check(prompt, len(self.prefix))
        target.set_public_prefix(configured)
        check(configured + [63], 0)
        check(configured + [64], len(configured))
        target.invalidate_prefix()
        check(configured + [64], 0)
        target.set_public_prefix([])
        check(configured + [64], 0)
        check(configured + [64], 0)

    def test_short_inputs_block_writes_and_failed_forward(self):
        first = Stage(self.full)
        target = Pipeline([first])
        reference = Pipeline([Stage(self.full)])
        target.set_public_prefix(self.prefix)
        prompt = self.prefix + [42]
        target.forward(prompt, 0)
        for short in (self.prefix, self.prefix[:-1]):
            self.assertEqual(target.forward(short, 0), reference.forward(short, 0))
            self.assertEqual(target.reused_prefix_tokens, 0)
        target.forward(prompt, 0)
        # Verification needs logits for every row and may overwrite the template.
        self.assertEqual(target.forward(prompt, 0, block=True),
                         reference.forward(prompt, 0, block=True))
        target.forward(prompt, 0)
        target.forward([250, 251], len(self.prefix) - 1, block=True)
        self.assertEqual(target.forward(prompt, 0), reference.forward(prompt, 0))
        self.assertEqual(target.reused_prefix_tokens, 0)
        with patch.object(first, "forward", side_effect=EOFError("stage lost")):
            with self.assertRaises(EOFError):
                target.forward(prompt, 0)
        self.assertEqual(target.forward(prompt, 0), reference.forward(prompt, 0))
        self.assertEqual(target.reused_prefix_tokens, 0)

    def test_startup_prepares_first_request_but_never_another_layout(self):
        target = Pipeline([Stage(self.full)])
        baseline = Pipeline([Stage(self.full)])
        target.set_public_prefix(self.prefix)
        target.prime_public_prefix()
        for suffix, reused in [([61, 62], 24), ([63], 24), ([64], 0)]:
            if not reused:
                target.stages[0] = Stage(self.full)
            prompt = self.prefix + suffix
            actual = decode(target, None, prompt, set(), 12, 0)
            self.assertEqual(actual["ids"], decode(baseline, None, prompt, set(), 12, 0)["ids"])
            self.assertEqual(target.reused_prefix_tokens, reused)

    def test_gateway_handover_starts_cold_even_if_the_stage_survives(self):
        from gateway.mlx_engine import LocalShards, MlxFactory, spec_for
        from gateway.placement import Plan, Stage as AssignedStage

        shards = LocalShards(self.model)
        factory = MlxFactory(spec_for("tiny", shards), shards, coordinator="head",
                             public_prefix=tuple(self.prefix))
        plan = Plan("tiny", (AssignedStage("head", "local", 0, 4),))
        with patch.object(shards, "paths", return_value=[self.full]):
            first = factory.build(plan)
            self.addCleanup(first.close)
            first.prime_public_prefix()
            observed = []

            def collect(step, candidates, committed, events):
                observed.append((step["reused_prefix_tokens"], step["prefill_tokens"]))

            prompt = self.prefix + [60, 61]
            for _ in range(2):
                first.generate(prompt, 1, set(), collect)
            second = factory.build(plan, previous=first)
            self.addCleanup(second.close)
            for _ in range(2):
                second.generate(prompt, 1, set(), collect)
        self.assertEqual(observed, [(24, 2), (24, 2), (0, 26), (24, 2)])

    def test_worker_receives_only_suffix_and_matches_uncached_ids(self):
        head, tail = prepare(self.model, 2, cache=self.cache)[2]
        last = self.enterContext(worker("local", tail, 1, 128, True, "blocks"))
        draft = Dedicated(self.enterContext(worker("local", self.full, 0, 128, True, "draft")))
        target = Pipeline([Stage(head), last])
        reference = Pipeline([Stage(self.full)])
        target.set_public_prefix(self.prefix)
        n = len(self.prefix)
        for suffix, mode, limit, reused in [
            ([4] * 49, "serial", 16, 0),
            ([5] * 44, "branches", 16, n),
            ([5] * 44, "branches", 16, n),  # Identical private text must be reprocessed.
            ([6], "serial", 1, n),
            ([7] * (CHUNK + 3), "adaptive", 8, n),
        ]:
            with self.subTest(mode=mode, length=len(suffix), limit=limit):
                prompt = self.prefix + suffix
                expected = decode(reference, None, prompt, set(), limit, 0)
                k = 0 if mode == "serial" else 4
                with patch.object(last, "forward", wraps=last.forward) as send:
                    actual = decode(target, draft if k else None, prompt, set(), limit, k,
                                    mode=mode)
                self.assertEqual(actual["ids"], expected["ids"])
                self.assertEqual(target.reused_prefix_tokens, reused)
                # Verify both the absolute KV offset and the actual number of rows sent.
                sent = [call.args for call in send.call_args_list]
                prefill = [(pos, x.shape[1]) for x, pos in sent if pos < len(prompt)]
                self.assertEqual(prefill, [(pos, min(CHUNK, len(prompt) - pos))
                                           for pos in range(reused, len(prompt), CHUNK)])
