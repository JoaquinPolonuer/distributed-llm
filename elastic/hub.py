"""Download only the tensors owned by this stage, using pinned Hub byte ranges."""
import fcntl
import hashlib
import http.client
import json
import re
import shutil
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .checkpoint import partition

MODELS = {
    "qwen72": ("mlx-community/Qwen2.5-72B-Instruct-4bit",
               "36a74b07390031bb18c9f12fb7c06699bc6273c4", [13, 18, 30, 19]),
    "gemma31": ("mlx-community/gemma-4-31b-it-8bit",
                "f5f3dc92ab4af76724c36c21eb6bedadb3a851be", [12, 17, 24, 7]),
}


def read_range(url, start, end):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end-1}"})
    response = urllib.request.urlopen(request, timeout=90)
    expected = f"bytes {start}-{end-1}/"
    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
        response.close()
        raise IOError(f"Rango incorrecto, se esperaba {expected}")
    return response


def get_header(source, name, folder):
    if not re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", name):
        raise ValueError(name)
    cache = folder / (name + ".header")
    if not cache.exists():
        with read_range(source + name, 0, 1 << 20) as r:
            raw = r.read()
        length, = struct.unpack("<Q", raw[:8])
        if length > len(raw) - 8:
            raise ValueError("Cabecera demasiado grande")
        cache.write_bytes(raw[:8+length])
    raw = cache.read_bytes()
    items = json.loads(raw[8:])
    items.pop("__metadata__", None)
    return name, len(raw), items


def layout(alias, hosts, sizes=None, root=Path(".cluster")):
    repo, sha, default = MODELS[alias]
    folder = root / "models" / repo.split("/")[1]
    source = f"https://huggingface.co/{repo}/resolve/{sha}/"
    if not (folder / (sha + ".ready")).exists():
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=sha, token=False, local_dir=folder,
                          allow_patterns=["*.json", "*.txt", "*.jinja", "README.md"])
        (folder / (sha + ".ready")).touch()
    config = json.loads((folder / "config.json").read_text())
    if config["model_type"] == "gemma4":
        config = dict(config["text_config"], model_type="gemma4_text",
                      quantization=config["quantization"], eos_token_id=config["eos_token_id"])
        if config["enable_moe_block"] or config["num_kv_shared_layers"] or config["hidden_size_per_layer_input"]:
            raise ValueError("Se admite la variante densa de Gemma 4 31B")
    ranges = partition(config["num_hidden_layers"], len(hosts)+1, sizes or default)
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    key = hashlib.sha256(json.dumps(["range-v1", repo, sha, ranges]).encode()).hexdigest()[:24]
    paths = [root / key / str(i) for i in range(len(ranges))]
    if all((p / "stage.json").exists() for p in paths):
        return folder, config, ranges, paths
    names = sorted(set(index.values()))
    with ThreadPoolExecutor(4) as pool:
        headers = list(pool.map(lambda n: get_header(source, n, folder), names))
    owner = {i: rank for rank, (a, b) in enumerate(ranges) for i in range(a, b)}
    entries = [[] for _ in paths]
    seen = set()
    for filename, base, items in headers:
        for raw, item in sorted(items.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            if raw in seen or index.get(raw) != filename:
                raise ValueError(f"Índice inválido: {raw}")
            seen.add(raw)
            if config["model_type"] == "gemma4_text" and not raw.startswith("language_model."):
                continue
            name = raw.removeprefix("language_model.").removeprefix("model.")
            rank = 0
            if name.startswith("layers."):
                _, num, tail = name.split(".", 2)
                rank = owner[int(num)]
                name = f"layers.{int(num)-ranges[rank][0]}.{tail}"
            a, b = item["data_offsets"]
            entries[rank].append((filename, base+a, base+b, name, item))
    if seen != set(index):
        raise ValueError("Faltan tensores en las cabeceras")
    for i, path in enumerate(paths):
        path.mkdir(exist_ok=True, parents=True)
        offset = 0
        header = {"__metadata__": {"format": "mlx"}}
        segments = []
        for fn, a, b, name, item in entries[i]:
            header[name] = dict(item, data_offsets=[offset, offset+b-a])
            offset += b-a
            if segments and segments[-1][0] == fn and segments[-1][2] == a:
                segments[-1][2] = b
            else:
                segments.append([fn, a, b])
        data = json.dumps(header, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        (path / "header.bin").write_bytes(struct.pack("<Q", len(data)) + data)
        meta = dict(config=config, rank=i, start=ranges[i][0], stop=ranges[i][1],
                    count=len(paths), key=key, source=source, segments=segments,
                    size=offset+len(data)+8)
        (path / "stage.json").write_text(json.dumps(meta))
    return folder, config, ranges, paths


def download(path):
    with (path / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _download(path)


def _download(path):
    meta = json.loads((path / "stage.json").read_text())
    dest = path / "weights.safetensors"
    header = (path / "header.bin").read_bytes()
    if dest.exists() and dest.stat().st_size == meta["size"]:
        with dest.open("rb") as f:
            if f.read(len(header)) == header:
                return
    part = path / "weights.part"
    if not part.exists():
        part.write_bytes(header)
    with part.open("r+b") as out:
        if out.read(len(header)) != header or part.stat().st_size > meta["size"]:
            raise ValueError(f"Cabecera parcial inválida: {part}")
        out.seek(0, 2)
        if shutil.disk_usage(path).free < meta["size"] - out.tell() + 3 * 2**30:
            raise OSError("Espacio insuficiente para conservar 3 GiB libres")
        stream_weights(meta, len(header), out)
    part.replace(dest)
    print(f"Etapa {meta['rank']} descargada", file=sys.stderr, flush=True)


def stream_weights(meta, header_size, out):
    """Write remaining tensor ranges to a file or a temporary memory buffer."""
    pos = header_size
    rank = meta["rank"]
    print(f"Etapa {rank}: {out.tell()/2**30:.2f} / {meta['size']/2**30:.2f} GiB",
          file=sys.stderr, flush=True)
    for filename, a, b in meta["segments"]:
        retries = 0
        while out.tell() < pos+b-a:
            start = a + out.tell() - pos
            end = min(b, start + (256 << 20))
            before = out.tell()
            try:
                with read_range(meta["source"]+filename, start, end) as response:
                    shutil.copyfileobj(response, out, length=1 << 20)
                if out.tell()-before != end-start:
                    raise IOError("Rango incompleto")
                retries = 0
            except (OSError, http.client.HTTPException) as exc:
                retries = retries + 1 if before == out.tell() else 1
                if retries > 6:
                    raise
                print(f"Etapa {rank}: reintentando desde {out.tell()} ({exc})",
                      file=sys.stderr, flush=True)
                time.sleep(min(30, 2**retries))
            if before >> 30 != out.tell() >> 30:
                print(f"Etapa {rank}: {out.tell()/2**30:.2f} GiB", file=sys.stderr, flush=True)
        pos += b-a
    if out.tell() != meta["size"]:
        raise IOError("Parte incompleta")


if __name__ == "__main__":
    download(Path(sys.argv[1]))
