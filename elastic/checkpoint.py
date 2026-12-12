"""Prepare contiguous text stages without materializing a full model in RAM."""

import hashlib
import json
import re
import struct
import tempfile
from pathlib import Path

DEFAULT_MODEL = "mlx-community/Qwen3-0.6B-4bit"
DEFAULT_REVISION = "73e3e38d981303bc594367cd910ea6eb48349da8"


def resolve(model, revision=None):
    local = Path(model).expanduser()
    if local.is_dir():
        if revision:
            raise ValueError("--revision solo se aplica a Hugging Face")
        return local.resolve()

    from huggingface_hub import snapshot_download, try_to_load_from_cache

    if model == DEFAULT_MODEL and not revision:
        revision = DEFAULT_REVISION
        # A pinned, complete snapshot also works on a LAN with no internet.
        files = ("config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "merges.txt", "vocab.json",
                 "added_tokens.json", "special_tokens_map.json")
        cached = [try_to_load_from_cache(model, name, revision=revision) for name in files]
        if all(isinstance(p, str) and Path(p).is_file() for p in cached):
            return Path(cached[0]).parent
    return Path(snapshot_download(
        model, revision=revision,
        allow_patterns=["*.json", "*.txt", "*.jinja", "model*.safetensors"],
    ))


def partition(layers, count, sizes=None):
    if not 1 <= count <= layers:
        raise ValueError(f"Se necesitan entre 1 y {layers} etapas")
    if sizes is None:
        q, r = divmod(layers, count)
        sizes = [q + (i < r) for i in range(count)]
    if len(sizes) != count or min(sizes) < 1 or sum(sizes) != layers:
        raise ValueError(f"Se necesitan {count} cantidades positivas que sumen {layers}")
    start = 0
    result = []
    for size in sizes:
        result.append((start, start + size))
        start += size
    return result


def tensors(path):
    # Safetensors uses a little-endian header length and relative byte offsets.
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if length > 100_000_000:
            raise ValueError(f"Cabecera inválida en {path}")
        metadata = json.loads(f.read(length))
        metadata.pop("__metadata__", None)
        size = path.stat().st_size
        for name, item in metadata.items():
            a, b = item["data_offsets"]
            if not 0 <= a <= b <= size - 8 - length:
                raise ValueError(f"Tensor incompleto: {name}")
            yield name, (path, 8 + length + a, b - a, item)


def write_shard(dest, entries):
    # Keep packed quantized weights and BF16 bytes unchanged. Bound scratch RAM
    # even when individual embeddings are hundreds of megabytes.
    header = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for name, (_, _, length, item) in entries.items():
        header[name] = dict(item, data_offsets=[offset, offset + length])
        offset += length
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / dest.name
        with target.open("wb") as out:
            out.write(struct.pack("<Q", len(data)))
            out.write(data)
            for path, pos, length, _ in entries.values():
                with path.open("rb") as src:
                    src.seek(pos)
                    while length:
                        block = src.read(min(length, 4 << 20))
                        if not block:
                            raise EOFError(f"Archivo truncado: {path}")
                        out.write(block)
                        length -= len(block)
        target.replace(dest)


def prepare(folder, count, sizes=None, cache=Path(".cluster")):
    config = json.loads((folder / "config.json").read_text())
    if config["model_type"] not in ("qwen3", "qwen2", "gemma4_text") or config.get("use_sliding_window"):
        raise ValueError("Se admite Qwen2/Qwen3 denso o Gemma 4 de texto en formato MLX")
    if config["model_type"] == "gemma4_text" and (
        config.get("enable_moe_block") or config.get("num_kv_shared_layers", 20)
        or config.get("hidden_size_per_layer_input", 256)
    ):
        raise ValueError("Se requiere Gemma 4 denso sin KV compartida ni embeddings por capa")
    layers = config["num_hidden_layers"]
    ranges = partition(layers, count, sizes)
    files = sorted(folder.glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No hay pesos MLX en {folder}")

    # Scope the disk cache to this checkpoint, partition and format version.
    sources = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    key = hashlib.sha256(json.dumps([1, config, sources, ranges]).encode()).hexdigest()[:24]
    root = cache / key
    root.mkdir(parents=True, exist_ok=True)
    owners = {i: rank for rank, (a, b) in enumerate(ranges) for i in range(a, b)}
    shards = [{} for _ in ranges]
    seen = set()
    for path in files:
        for name, entry in tensors(path):
            if name in seen:
                raise ValueError(f"Peso duplicado: {name}")
            seen.add(name)
            match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
            if match:
                index = int(match[1])
                rank = owners[index]
                name = f"layers.{index - ranges[rank][0]}.{match[2]}"
            else:
                # The coordinator runs both projections, sharing tied weights.
                rank = 0
                if config["tie_word_embeddings"] and name.startswith("lm_head."):
                    continue
                name = name.removeprefix("model.")
            shards[rank][name] = entry
    paths = []
    for rank, ((a, b), entries) in enumerate(zip(ranges, shards)):
        stage = root / str(rank)
        stage.mkdir(exist_ok=True)
        weights = stage / "weights.safetensors"
        if not weights.exists():
            write_shard(weights, entries)
        meta = dict(config=config, start=a, stop=b, rank=rank, count=count, key=key)
        manifest = stage / "stage.json"
        if not manifest.exists():
            manifest.write_text(json.dumps(meta))
        paths.append(stage)
    return config, ranges, paths
