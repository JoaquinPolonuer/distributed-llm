import json
import sys
from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models import gemma4_text, qwen2, qwen3

ARCH = {"qwen2": qwen2, "qwen3": qwen3, "gemma4_text": gemma4_text}


@contextmanager
def loaded_stage(path):
    """Keep at most this shard resident during inference, within Metal's budget."""
    previous = None
    if mx.metal.is_available():
        budget = mx.device_info()["max_recommended_working_set_size"]
        size = (path / "weights.safetensors").stat().st_size
        try:
            previous = mx.set_wired_limit(min(size, budget))
        except (ValueError, RuntimeError) as exc:
            print(f"Metal no pudo mantener la etapa en memoria: {exc}", file=sys.stderr)
    try:
        yield Stage(path)
    finally:
        if previous is not None:
            mx.synchronize()
            mx.set_wired_limit(previous)


class Blocks(nn.Module):
    def __init__(self, args, start, stop):
        super().__init__()
        if args.model_type == "gemma4_text":
            self.layers = [gemma4_text.DecoderLayer(args, i) for i in range(start, stop)]
        else:
            block = ARCH[args.model_type].TransformerBlock
            self.layers = [block(args) for _ in range(start, stop)]
        if start == 0:
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            if not args.tie_word_embeddings:
                self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)


class Stage:
    def __init__(self, path):
        self.meta = json.loads((path / "stage.json").read_text())
        config = self.meta["config"]
        self.args = ARCH[config["model_type"]].ModelArgs.from_dict(config)
        self.gemma = self.args.model_type == "gemma4_text"
        start, stop = self.meta["start"], self.meta["stop"]
        self.net = Blocks(self.args, start, stop)
        weights = mx.load(str(path / "weights.safetensors"))
        if q := config.get("quantization"):
            def predicate(name, module):
                if name + ".scales" not in weights:
                    return False
                original = name
                if name.startswith("layers."):
                    _, index, suffix = name.split(".", 2)
                    original = f"layers.{start + int(index)}.{suffix}"
                if name != "lm_head":
                    original = "model." + original
                return q.get(original, True)

            nn.quantize(self.net, group_size=q["group_size"], bits=q["bits"],
                        mode=q.get("mode", "affine"), class_predicate=predicate)
        self.net.load_weights(list(weights.items()), strict=True)
        self.net.eval()
        mx.eval(self.net.parameters())
        self.cache = [
            RotatingKVCache(max_size=self.args.sliding_window, keep=0)
            if self.gemma and layer.layer_type == "sliding_attention" else KVCache()
            for layer in self.net.layers
        ]

    def embed(self, ids):
        x = self.net.embed_tokens(ids)
        return x * (self.args.hidden_size ** 0.5) if self.gemma else x

    def forward(self, x, position):
        if any(c.offset != position for c in self.cache):
            raise ValueError(f"Posición KV incorrecta en etapa {self.meta['rank']}")
        masks = {}
        for layer, cache in zip(self.net.layers, self.cache):
            window = self.args.sliding_window if isinstance(cache, RotatingKVCache) else None
            if window not in masks:
                masks[window] = create_attention_mask(x, cache, window_size=window)
            if self.gemma:
                x, _, _ = layer(x, masks[window], cache)
            else:
                x = layer(x, masks[window], cache)
        mx.eval(x, [c.state for c in self.cache])
        return x

    def predict(self, hidden):
        x = self.net.norm(hidden[:, -1:, :])
        if self.args.tie_word_embeddings:
            logits = self.net.embed_tokens.as_linear(x)
        else:
            logits = self.net.lm_head(x)
        if self.gemma and self.args.final_logit_softcapping:
            logits = gemma4_text.logit_softcap(self.args.final_logit_softcapping, logits)
        return mx.argmax(logits[0, -1]).item()
