import io
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from elastic.__main__ import generate, reference
from elastic.checkpoint import partition, prepare, tensors
from elastic.cluster import upload_weights, validate, worker
from elastic.model import ARCH, Stage
from elastic.wire import CHUNK, receive, send


class PipelineTests(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(partition(28, 3), [(0, 10), (10, 19), (19, 28)])
        self.assertEqual(partition(28, 2, [11, 17]), [(0, 11), (11, 28)])
        for count, sizes in [(0, None), (29, None), (2, [28]), (2, [0, 28]), (2, [1, 1])]:
            with self.assertRaises(ValueError):
                partition(28, count, sizes)

    def test_host(self):
        validate("user@another-mac.local")
        for host in ["-V", "a@host;echo", "user@-option", "a b", ""]:
            with self.assertRaises(ValueError):
                validate(host)

    def test_resume_weights(self):
        # Run the remote shell commands against a local temporary directory.
        with tempfile.TemporaryDirectory() as tmp, \
                patch("elastic.cluster.REMOTE", tmp), \
                patch("elastic.cluster.ssh_options", return_value=["sh"]):
            source = Path(tmp) / "weights.safetensors"
            source.write_bytes(bytes(range(256)) * 8192)
            dest = Path(tmp) / "stage" / source.name
            dest.parent.mkdir()
            partial = dest.with_suffix(".safetensors.part")
            partial.write_bytes(source.read_bytes()[:12345])
            upload_weights("-c", source.parent, "stage")
            self.assertFalse(partial.exists())
            self.assertEqual(source.read_bytes(), dest.read_bytes())
            with patch("elastic.cluster.hashlib.file_digest") as digest:
                upload_weights("-c", source.parent, "stage")
                digest.assert_not_called()

    def test_binary_protocol(self):
        for dtype in (mx.float16, mx.bfloat16, mx.float32):
            x = mx.arange(48).reshape(1, 3, 16).astype(dtype)
            buf = io.BytesIO()
            send(buf, x, 1, 37, compute_ns=12345678)
            data = buf.getvalue()
            _, duration = receive(io.BytesIO(data), 1, 37, 16, 3, with_time=True)
            self.assertEqual(duration, 12345678)
            y = receive(io.BytesIO(data), 1, 37, 16, 3)
            self.assertEqual(x.dtype, y.dtype)
            self.assertTrue(mx.array_equal(x, y).item())
            with self.assertRaises(EOFError):
                receive(io.BytesIO(data[:-1]), 1, 37, 16)
            with self.assertRaises(ValueError):
                receive(io.BytesIO(data), 1, 38, 16)

    def make_model(self, path, tied, bits, arch):
        config = dict(model_type=arch, hidden_size=128, num_hidden_layers=4,
                      intermediate_size=256, num_attention_heads=2, head_dim=64,
                      num_key_value_heads=1, vocab_size=256, max_position_embeddings=512,
                      rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=tied)
        mx.random.seed(42)
        if arch == "gemma4_text":
            config.update(hidden_size_per_layer_input=0, num_kv_shared_layers=0,
                          num_global_key_value_heads=1, global_head_dim=64,
                          sliding_window=128, sliding_window_pattern=2, attention_k_eq_v=True)
        module = ARCH[arch]
        model = module.Model(module.ModelArgs.from_dict(config))
        if bits:
            config["quantization"] = {"bits": bits, "group_size": 64}
            nn.quantize(model, **config["quantization"])
        (path / "config.json").write_text(json.dumps(config))
        items = tree_flatten(model.parameters())
        for i in range(2):
            mx.save_safetensors(str(path / f"model-{i}.safetensors"), dict(items[i::2]))

    def check_pipeline(self, tied, subprocesses, bits=None, arch="qwen3"):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            path = Path(tmp)
            self.make_model(path, tied, bits, arch)
            _, _, dirs = prepare(path, 3, [1, 2, 1], cache=path / "cache")
            for directory in dirs[1:]:
                keys = dict(tensors(directory / "weights.safetensors"))
                self.assertTrue(all(k.startswith("layers.") for k in keys))
            stages = [Stage(dirs[0])]
            for i in (1, 2):
                if subprocesses:
                    stages.append(stack.enter_context(worker("local", dirs[i], i, 128, i == 2)))
                else:
                    stages.append(Stage(dirs[i]))
            prompt = [i % 256 for i in range(CHUNK + 7)]
            stats = [] if subprocesses else None
            actual = list(generate(stages, prompt, 5, set(), stats))
            if subprocesses:
                self.assertEqual([s["phase"] for s in stats], ["prefill"]*2 + ["decode"]*4)
                for step in stats:
                    self.assertEqual(step["stages"][0]["transport_s"], 0)
                    for stage in step["stages"][1:]:
                        self.assertGreater(stage["compute_s"], 0)
                        self.assertGreater(stage["transport_s"], 0)
                        self.assertGreater(stage["payload_bytes"], 0)
            self.assertEqual(len(actual), 5)
            self.assertEqual(actual, reference(path, prompt, 5, set()))
            self.assertEqual(stages[0].cache[0].offset, len(prompt) + 4)
            with self.assertRaises(ValueError):
                stages[0].forward(mx.zeros((1, 1, 128)), 0)
            one = prepare(path, 1, cache=path / "cache")[2][0]
            self.assertEqual(list(generate([Stage(one)], prompt, 5, {actual[0]})), actual[:1])

    def test_quantized_tied_subprocesses(self):
        self.check_pipeline(True, True, bits=4)

    def test_three_bit_separate_head(self):
        self.check_pipeline(False, True, bits=3)

    def test_qwen2_bias_and_untied_head(self):
        self.check_pipeline(False, True, bits=4, arch="qwen2")

    def test_gemma4_sliding_and_global_attention(self):
        self.check_pipeline(True, True, bits=8, arch="gemma4_text")

    def test_untied(self):
        self.check_pipeline(False, False)
