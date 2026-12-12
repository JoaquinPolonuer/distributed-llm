import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from .checkpoint import DEFAULT_MODEL, prepare, resolve


def generate(stages, tokens, limit, eos, times=None):
    import mlx.core as mx
    from .wire import CHUNK

    first = stages[0]
    position = 0

    def forward(ids, phase):
        nonlocal position
        step = []
        x = first.embed(mx.array([ids]))
        for rank, stage in enumerate(stages):
            in_bytes = x.nbytes
            start = perf_counter()
            x = stage.forward(x, position)
            if times is not None:
                elapsed = perf_counter() - start
                compute = stage.compute_ns / 1e9 if rank else elapsed
                step.append(dict(compute_s=compute, transport_s=elapsed-compute,
                                 payload_bytes=in_bytes+x.nbytes if rank else 0))
        if times is not None:
            times.append(dict(phase=phase, position=position, rows=len(ids), stages=step))
        position += len(ids)
        return x

    for i in range(0, len(tokens), CHUNK):
        x = forward(tokens[i:i + CHUNK], "prefill")
    for step in range(limit):
        if step:
            x = forward([token], "decode")
        token = first.predict(x)
        yield token
        if token in eos:
            break


def reference(folder, tokens, limit, eos):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model
    from .wire import CHUNK

    model, _ = load_model(folder)
    cache = make_prompt_cache(model)
    for i in range(0, len(tokens), CHUNK):
        logits = model(mx.array([tokens[i:i + CHUNK]]), cache=cache)
        mx.eval(logits)
    result = []
    for i in range(limit):
        if i:
            logits = model(mx.array([[result[-1]]]), cache=cache)
        result.append(mx.argmax(logits[0, -1]).item())
        if result[-1] in eos:
            break
    return result


def run(paths, hosts, config, tokens, limit, tokenizer, metrics=None):
    from .cluster import worker
    from .model import loaded_stage

    with ExitStack() as stack:
        setup = perf_counter()
        stages = [stack.enter_context(loaded_stage(paths[0]))]
        for rank, host in enumerate(hosts, 1):
            stages.append(stack.enter_context(worker(
                host, paths[rank], rank, config["hidden_size"], rank == len(hosts)
            )))
        out = []
        decode = tokenizer.detokenizer
        decode.reset()
        start = perf_counter()
        print(f"Etapas listas en {start - setup:.2f} s (sincronización y carga)", file=sys.stderr)
        times = []
        for token in generate(stages, tokens, limit, tokenizer.eos_token_ids, times):
            if not out:
                first = perf_counter()
            out.append(token)
            if token not in tokenizer.eos_token_ids:
                decode.add_token(token)
                print(decode.last_segment, end="", flush=True)
        end = perf_counter()
        decode.finalize()
        print(decode.last_segment, flush=True)
        print(f"{len(out)} tokens en {end - start:.2f} s (incluye prompt)",
              file=sys.stderr)
        print(f"Primer token en {first - start:.2f} s", file=sys.stderr)
        if len(out) > 1:
            print(f"Después del primero, {(len(out) - 1) / (end - first):.2f} tokens/s",
                  file=sys.stderr)
        if metrics is not None:
            metrics.update(setup_s=start-setup, first_s=first-start, decode_s=end-first,
                           prompt_tokens=len(tokens), output_tokens=len(out), steps=times)
        if len(out) > 1:
            transfers = sum(t["transport_s"] for s in times if s["phase"] == "decode"
                            for t in s["stages"])
            print(f"Transporte y conversión: {transfers/(end-first):.1%} de la generación "
                  f"({1000*transfers/(len(out)-1):.1f} ms/token)", file=sys.stderr)
        return out


def main():
    p = argparse.ArgumentParser(description="Inferencia por capas en Macs Apple Silicon")
    p.add_argument("prompt")
    p.add_argument("--model", default=DEFAULT_MODEL, help="qwen72, gemma31, ruta MLX o ID de Hugging Face")
    p.add_argument("--revision", help="Commit de Hugging Face")
    p.add_argument("--host", action="append", default=[], help="usuario@Mac o local. Repetible")
    p.add_argument("--layers", help="Capas por Mac en orden, por ejemplo 10,18")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--metrics", type=Path, help="Agregar tiempos por etapa en JSONL sin texto ni hosts")
    p.add_argument("--verify", action="store_true", help="Comparar con MLX-LM completo en esta Mac")
    args = p.parse_args()
    if args.max_tokens < 1:
        p.error("--max-tokens debe ser positivo")
    from mlx_lm.utils import load_tokenizer
    from .cluster import validate

    for host in args.host:
        validate(host)
    sizes = list(map(int, args.layers.split(","))) if args.layers else None
    from .hub import MODELS, layout, download
    if args.model in MODELS:
        if args.verify or args.revision:
            p.error("Las descargas por etapas usan una revisión fija y no tienen copia local completa")
        folder, config, ranges, paths = layout(args.model, args.host, sizes)
        for host, path in zip(["local", *args.host], paths):
            if host == "local":
                download(path)
    else:
        folder = resolve(args.model, args.revision)
        config, ranges, paths = prepare(folder, len(args.host) + 1, sizes)
    tokenizer = load_tokenizer(folder, eos_token_ids=config["eos_token_id"])
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], tokenize=True, return_dict=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    if not tokens or len(tokens) + args.max_tokens > config["max_position_embeddings"]:
        p.error("El prompt y la respuesta deben entrar en el contexto del modelo")
    for host, (a, b), path in zip(["coordinadora", *args.host], ranges, paths):
        size = json.loads((path / "stage.json").read_text()).get("size")
        mb = (size or (path / "weights.safetensors").stat().st_size) / 2**20
        print(f"{host}  capas {a}–{b - 1}  {mb:.1f} MiB", file=sys.stderr)
    metrics = dict(model=folder.name, layers=ranges)
    result = run(paths, args.host, config, tokens, args.max_tokens, tokenizer, metrics)
    if args.metrics:
        with args.metrics.open("a") as f:
            print(json.dumps(metrics), file=f)
    if args.verify:
        expected = reference(folder, tokens, args.max_tokens, tokenizer.eos_token_ids)
        if result != expected:
            raise SystemExit(f"Tokens distintos. Pipeline {result}, referencia {expected}")
        print(f"Verificado con MLX-LM. IDs idénticos {result}", file=sys.stderr)


if __name__ == "__main__":
    main()
