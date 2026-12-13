import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from elastic.__main__ import reference
from elastic.ab import summarize
from elastic.ab_report import aggregate
from elastic.ahead import prepare_branches
from elastic.checkpoint import prepare
from elastic.cluster import worker
from elastic.model import ARCH, loaded_stage
from elastic.speculative import Dedicated, Pipeline, decode, verify


class VerifyTests(unittest.TestCase):
    def test_lookahead_keys_use_correction_or_bonus(self):
        model = Mock()
        stage = Mock()
        model.stages = [stage]
        stage.forward.return_value = mx.zeros((1, 3, 8))
        # If the proposal [1, 2] was wrong after 0 or 1 matches, the best
        # alternative is 3 or 0 respectively. Full acceptance predicts 1.
        stage.logits.return_value = mx.array([[0., 5., 1., 4.],
                                              [4., 0., 5., 1.],
                                              [2., 5., 0., 1.]])
        model.propose.return_value = [3, 3]
        result = prepare_branches(model, [2], 9, [1, 2], 2, set(), "branches", 10)
        self.assertEqual([r[0] for r in result], [[1, 2, 1], [1, 0], [3]])
        self.assertEqual([c.args[1] for c in model.propose.call_args_list], [12, 11, 10])
        self.assertEqual(prepare_branches(model, [2], 9, [1, 2], 2, set(), "one", 10),
                         result[:1])
        self.assertEqual(prepare_branches(model, [2], 9, [1, 2], 2, {3}, "branches", 3), [])

    def test_matched_report(self):
        row = dict(mode="A", target="qwen72", draft=None, k=0, match=True,
                   same_across_modes=True, ids=[1, 2, 3], prompt_hash="a", prompt="suma",
                   total_s=4, decode_s=2, proposed=0, accepted=0, draft_s=0,
                   verify_s=2, target_transport_s=0.1, draft_transport_s=0)
        spec = dict(row, draft="0.5", k=2, decode_s=1, proposed=2, accepted=1,
                    draft_s=0.2, verify_s=0.8, total_s=3)
        stats = aggregate([spec, row])["A", "0.5", 2]
        self.assertEqual(stats["speedup"], 2)
        self.assertEqual(stats["acceptance"], 0.5)
        self.assertEqual(stats["transport_ms"], 50)
        with self.assertRaises(ValueError):
            aggregate([row, dict(spec, ids=[1, 2, 4])])
        with self.assertRaises(ValueError):
            aggregate([row, dict(spec, prompt_hash="b")])

    def test_step_observer_sees_every_committed_token(self):
        prompt = [1, 2, 3]
        truth = [*prompt, *range(10, 30)]

        class Target:
            transport_s = 0.0

            def forward(self, ids, pos, block=False, *, events=None):
                rows = range(len(ids)) if block else [len(ids) - 1]
                return [truth[pos + i + 1] for i in rows]

        class Draft:
            transport_s = 0.0

            def propose(self, ids, pos, n, eos):
                start = pos + len(ids)
                return [truth[p] if p % 3 else -1 for p in range(start, start + n)]

        calls = []
        result = decode(Target(), Draft(), prompt, set(), 12, 4,
                        on_step=lambda *args: calls.append(args))
        self.assertEqual(result["ids"], truth[3:15])
        self.assertEqual(calls[0][0]["phase"], "prefill")
        self.assertEqual(calls[0][1:], ([], [truth[3]], []))
        self.assertEqual(len(calls) - 1, len(result["steps"]))
        self.assertEqual([t for _, _, committed, _ in calls for t in committed], result["ids"])
        for (step, candidates, committed, events), recorded in zip(calls[1:], result["steps"]):
            self.assertIs(step, recorded)
            self.assertEqual(committed[:step["accepted"]], candidates[:step["accepted"]])
            self.assertEqual(len(committed), step["emitted"])
            self.assertEqual(events, [])
        self.assertTrue(any(s["accepted"] < s["proposed"] for s in result["steps"]))

    def test_first_partial_all_and_eos(self):
        target = [4, 5, 6, 7]
        self.assertEqual(verify([0, 5, 6], target, set()), ([4], 0))
        self.assertEqual(verify([4, 5, 0], target, set()), ([4, 5, 6], 2))
        self.assertEqual(verify([4, 5, 6], target, set()), (target, 3))
        self.assertEqual(verify([4, 5, 6], target, {5}), ([4, 5], 2))
        self.assertEqual(verify([4, 1, 6], target, {5}), ([4, 5], 1))
        self.assertEqual(verify([], [7], {7}), ([7], 0))
        with self.assertRaises(ValueError):
            verify([1], [2], set())

    def tiny(self, path, seed):
        path.mkdir()
        cfg = dict(model_type="qwen2", hidden_size=128, num_hidden_layers=4,
                   intermediate_size=256, num_attention_heads=2, num_key_value_heads=1,
                   vocab_size=256, rms_norm_eps=1e-6, tie_word_embeddings=False,
                   quantization=dict(bits=4, group_size=64))
        mx.random.seed(seed)
        module = ARCH["qwen2"]
        model = module.Model(module.ModelArgs.from_dict(cfg))
        nn.quantize(model, bits=4, group_size=64)
        mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
        (path / "config.json").write_text(json.dumps(cfg))

    def test_remote_blocks_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            path = root / "target"
            other = root / "other"
            self.tiny(path, 23)
            self.tiny(other, 24)

            def parts(folder, n):
                return prepare(folder, n, cache=root / "cache")[2]

            p = parts(path, 4)
            with loaded_stage(parts(path, 2)[0], stop=1) as short:
                self.assertEqual(len(short.net.layers), 1)
                self.assertEqual(len(short.cache), 1)
            with self.assertRaises(ValueError):
                with loaded_stage(p[0], stop=2):
                    pass
            first = stack.enter_context(loaded_stage(p[0], p[1]))
            last = stack.enter_context(worker("local", p[3], 3, 128, True, "blocks", p[2]))
            target = Pipeline([first, last])
            dedicated = Dedicated(stack.enter_context(worker(
                "local", parts(path, 1)[0], 0, 128, True, "draft")))
            d = parts(other, 2)
            split = Pipeline([stack.enter_context(loaded_stage(d[0])),
                              stack.enter_context(worker("local", d[1], 1, 128, True, "blocks"))])
            prompt = [i % 256 for i in range(261)]
            truth = reference(path, prompt, 14, set())
            for draft, k in ((None, 0), (dedicated, 4), (split, 4), (split, 2), (dedicated, 1)):
                result = decode(target, draft, prompt, set(), 14, k)
                self.assertEqual(result["ids"], truth)
                metrics = summarize(result)
                self.assertGreater(metrics["tps"], 0)
                self.assertGreater(metrics["target_transport_s"], 0)
                self.assertLess(metrics["target_transport_s"], metrics["verify_s"])
                self.assertLessEqual(metrics["draft_transport_s"], metrics["draft_s"])
                self.assertEqual(sum(s["emitted"] for s in result["steps"]), 13)
                self.assertEqual(metrics["draft_transport_s"] > 0, bool(k))
                if draft is dedicated:
                    self.assertTrue(all(s["proposed"] == s["accepted"] for s in result["steps"]))
                if draft is split:
                    self.assertTrue(any(s["accepted"] < s["proposed"] for s in result["steps"]))
            mismatched = Dedicated(stack.enter_context(worker(
                "local", parts(other, 1)[0], 0, 128, True, "draft")))
            for mode in ("one", "branches"):
                for drafter in (dedicated, mismatched):
                    prefill, seen = [], []

                    def observe(step, candidates, committed, events):
                        bucket = prefill if step.get("phase") == "prefill" else seen
                        bucket.extend(events)

                    row = decode(target, drafter, prompt, set(), 14, 4, mode=mode,
                                 trace=True, on_step=observe)
                    self.assertTrue(any(lane == 1 and kind == "target"
                                        for lane, kind, *_ in prefill))
                    # The result contains only decode intervals, after normalization.
                    self.assertEqual(len(seen), len(row["events"]))
                    self.assertEqual(row["ids"], truth)
                    self.assertTrue(any(kind == "ahead" for _, kind, *_ in row["events"]))
                    self.assertTrue(all(0 <= a <= b <= row["decode_s"]
                                        for _, _, a, b in row["events"]))
                    if drafter is dedicated:
                        self.assertTrue(row["steps"][1]["hit"])
                    else:
                        self.assertTrue(any(not s["hit"] for s in row["steps"][1:]))
                    for limit in (1, 2, 3, 6, 7, 11):
                        self.assertEqual(decode(target, drafter, prompt[:3], set(), limit,
                                                4, mode=mode)["ids"],
                                         reference(path, prompt[:3], limit, set()))
            eos = {truth[3]}
            self.assertEqual(decode(target, dedicated, prompt, eos, 14, 4, mode="branches")["ids"],
                             truth[:truth.index(truth[3])+1])
            self.assertEqual(decode(target, dedicated, prompt, eos, 14, 4)["ids"],
                             truth[:truth.index(truth[3])+1])
            self.assertEqual(decode(target, split, prompt, set(), 1, 4)["ids"], truth[:1])
            self.assertEqual(decode(target, dedicated, prompt[:3], set(), 8, 3)["ids"],
                             reference(path, prompt[:3], 8, set()))
