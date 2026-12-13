import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from elastic.checkpoint import tensors
from elastic.hub import MODELS, download, layout, read_range


class HubTests(unittest.TestCase):
    def test_whole_file_is_not_a_valid_range(self):
        with patch("urllib.request.urlopen") as response:
            response.return_value.status = 200
            with self.assertRaises(OSError):
                read_range("https://example.invalid/model", 10, 30)
            response.return_value.close.assert_called_once()

    def test_ranges_resume_and_reindex(self):
        import mlx.core as mx
        from elastic.model import read_weights

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, sha, _ = MODELS["gemma31"]
            folder = root / "models" / repo.split("/")[1]
            folder.mkdir(parents=True)
            (folder / (sha + ".ready")).touch()
            cfg = dict(model_type="gemma4", eos_token_id=[1], quantization={},
                       text_config=dict(num_hidden_layers=4, num_kv_shared_layers=0,
                                        hidden_size_per_layer_input=0, enable_moe_block=False))
            (folder / "config.json").write_text(json.dumps(cfg))
            files = {}
            index = {}
            for i in range(2):
                filename = f"model-0000{i+1}-of-00002.safetensors"
                weights = {f"language_model.model.layers.{j}.weight": mx.array([j])
                           for j in [i, i+2]}
                weights[f"vision_tower.layers.{i}.weight"] = mx.array([100])
                if i == 0:
                    weights["language_model.model.embed_tokens.weight"] = mx.array([13])
                mx.save_safetensors(str(root / filename), weights)
                files[filename] = (root / filename).read_bytes()
                index.update(dict.fromkeys(weights, filename))
            (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

            def fetch(url, start, end):
                return io.BytesIO(files[url.split("/")[-1]][start:end])

            with patch("elastic.hub.read_range", side_effect=fetch) as remote:
                _, _, _, paths = layout("gemma31", ["host"], [2, 2], root)
                download(paths[0])
                p = paths[1]
                ram = read_weights(p, json.loads((p / "stage.json").read_text()))
                self.assertFalse((p / "weights.safetensors").exists())
                self.assertEqual(ram["layers.0.weight"].item(), 2)
                self.assertEqual(ram["layers.1.weight"].item(), 3)
                (p / "weights.part").write_bytes((p / "header.bin").read_bytes() + b"\x02")
                download(p)
                remote.reset_mock()
                download(p)
                remote.assert_not_called()
            for i, path in enumerate(paths):
                file = path / "weights.safetensors"
                self.assertFalse(any("vision" in k for k, _ in tensors(file)))
                weights = mx.load(str(file))
                self.assertEqual("embed_tokens.weight" in weights, i == 0)
                for j in range(2):
                    self.assertEqual(weights[f"layers.{j}.weight"].item(), 2*i+j)
