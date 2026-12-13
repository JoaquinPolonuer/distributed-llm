"""A single dedicated draft vs. one sharded draft, with matched greedy controls."""

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

from mlx_lm.utils import load_tokenizer

from .checkpoint import prepare
from .cluster import worker, validate
from .hub import layout, download
from .model import loaded_stage
from .speculative import Dedicated, Pipeline, decode

DRAFTS = {
    "0.5": "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
    "1.5": "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
}
PROMPTS = {
    "suma": "Si cuatro computadoras tienen 16, 16, 24 y 24 GB de RAM, ¿cuánta memoria tienen en total? Explicá la cuenta en una sola oración.",
    "python": "Escribí solo una función Python llamada unicos(xs) que elimine duplicados de una lista de enteros conservando el orden de aparición. Sin Markdown ni explicaciones.",
}


def draft_folder(size, target_folder):
    from huggingface_hub import snapshot_download
    name = f"Qwen2.5-{size}B-Instruct-4bit"
    folder = Path(".cluster/models") / name
    if not all((folder / name).is_file() for name in
               ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")):
        snapshot_download(f"mlx-community/{name}", revision=DRAFTS[size], token=False,
                          local_dir=folder, allow_patterns=["*.safetensors", "*.json", "*.txt"])
    for file in ("tokenizer.json", "tokenizer_config.json"):
        if (folder / file).read_bytes() != (target_folder / file).read_bytes():
            raise ValueError(f"{file} incompatible con el target")
    return folder.resolve()


@contextmanager
def target_pipeline(mode, hosts, ram_tail=False):
    """In A redistribute the M5's layers without duplicating the full target."""
    folder, cfg, ranges, paths = layout("qwen72", hosts)
    download(paths[0])
    extras = {}
    stops = {}
    if mode == "A":
        _, _, _, pieces = layout("qwen72", [*hosts, None], [13, 8, 10, 30, 19])
        _, _, _, tail = layout("qwen72", [*hosts, None], [13, 18, 23, 7, 19])
        extras = {0: pieces[1], 2: pieces[2], 3: tail[3]}
        stops[2] = 54
        download(extras[0])
        ranges = [(0, 21), (21, 54), (54, 80)]
    with ExitStack() as stack:
        stages = [stack.enter_context(loaded_stage(paths[0], extras.get(0)))]
        for rank, host in enumerate(hosts, 1):
            if mode == "A" and rank == 1:
                continue
            stages.append(stack.enter_context(worker(
                host, paths[rank], rank, cfg["hidden_size"], rank == len(hosts),
                mode="blocks", extra=extras.get(rank), stop=stops.get(rank),
                ram_extra=ram_tail and rank == 3
            )))
        yield Pipeline(stages), ranges


@contextmanager
def draft_pipeline(mode, hosts, folder):
    count = 1 if mode == "A" else len(hosts) + 1
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=".cluster"))
        cfg, ranges, paths = prepare(folder, count, cache=Path(tmp))
        width = cfg["hidden_size"]
        if mode == "A":
            remote = stack.enter_context(worker(hosts[0], paths[0], 0, width, True, mode="draft"))
            yield Dedicated(remote), ranges
        else:
            stages = [stack.enter_context(loaded_stage(paths[0]))]
            for rank, host in enumerate(hosts, 1):
                stages.append(stack.enter_context(worker(
                    host, paths[rank], rank, width, rank == len(hosts), mode="blocks"
                )))
            yield Pipeline(stages), ranges


def summarize(row):
    steps = row["steps"]
    proposed = sum(s["proposed"] for s in steps)
    accepted = sum(s["accepted"] for s in steps)
    return dict(tps=(len(row["ids"]) - 1) / row["decode_s"] if steps else 0,
                proposed=proposed, accepted=accepted,
                draft_transport_s=sum(s["draft_transport_s"] for s in steps),
                target_transport_s=sum(s["target_transport_s"] for s in steps),
                draft_s=sum(s["draft_s"] for s in steps),
                verify_s=sum(s["verify_s"] for s in steps))


def benchmark(args, hosts):
    folder, cfg, _, _ = layout("qwen72", hosts)
    tokenizer = load_tokenizer(folder, eos_token_ids=cfg["eos_token_id"])
    eos = tokenizer.eos_token_ids
    models = {size: draft_folder(size, folder) for size in args.drafts}
    prompts = {"custom": args.prompt} if args.prompt else PROMPTS
    encoded = {name: tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, return_dict=False,
        add_generation_prompt=True) for name, text in prompts.items()}
    contexts = [cfg["max_position_embeddings"]]
    for folder in models.values():
        contexts.append(json.loads((folder / "config.json").read_text())["max_position_embeddings"])
    if any(len(ids) + args.max_tokens > min(contexts) for ids in encoded.values()):
        raise ValueError("El prompt y la respuesta exceden el contexto")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    expected = {}
    valid = True
    for mode in args.modes:
        start = perf_counter()
        print(f"Cargando target {mode}", flush=True)
        with target_pipeline(mode, hosts, args.ram_tail) as (target, ranges):
            print(f"Target {ranges} listo en {perf_counter()-start:.1f}s", flush=True)
            controls = {}
            for size in [None, *models]:
                with ExitStack() as stack:
                    draft, parts = (None, []) if size is None else stack.enter_context(
                        draft_pipeline(mode, hosts, models[size]))
                    ks = args.k if size else [0]
                    for k in ks:
                        label = f"{size}B" if size else "greedy"
                        print(f"{mode}  draft={label} {parts}  k={k}  calentando", flush=True)
                        decode(target, draft, next(iter(encoded.values())), eos, k+3, k)
                        for trial in range(args.repeats):
                            for name, ids in encoded.items():
                                row = decode(target, draft, ids, eos, args.max_tokens, k)
                                row.update(summarize(row))
                                result = row["ids"]
                                if size is None:
                                    controls.setdefault(name, result)
                                    expected.setdefault(name, result)
                                match = result == controls[name]
                                same = result == expected[name]
                                valid &= match and same
                                row.update(mode=mode, target="qwen72", draft=size, k=k,
                                           trial=trial, prompt=name,
                                           target_layers=ranges, draft_layers=parts,
                                           match=match, same_across_modes=same,
                                           prompt_hash=hashlib.sha256(bytes(str(ids), "ascii")).hexdigest())
                                with args.output.open("a") as f:
                                    print(json.dumps(row), file=f)
                                print(f"{name}  {len(result)} tokens  {row['tps']:.2f} tok/s  "
                                      f"{row['total_s']:.2f}s  aceptados {row['accepted']}/{row['proposed']}  "
                                      f"idéntico={match}  misma referencia={same}", flush=True)
                                if size is None or not match:
                                    print(tokenizer.decode(result), flush=True)
                del draft
        # Release local layers before loading the next target on 16 GB Macs.
        del target
    return valid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", choices=("A", "B"), default=["A", "B"])
    p.add_argument("--drafts", nargs="+", choices=DRAFTS, default=list(DRAFTS))
    p.add_argument("--k", type=int, nargs="+", default=[4])
    p.add_argument("--prompt")
    p.add_argument("--ram-tail", action="store_true",
                   help="Cargar en RAM las 7 capas adicionales de la última Mac en A si le falta disco")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path(".cluster/ab.jsonl"))
    args = p.parse_args()
    if not all(1 <= k <= 16 for k in args.k) or args.repeats < 1 or args.max_tokens < 2:
        p.error("Usá K de 1 a 16, repeticiones positivas y al menos dos tokens")
    hosts = [h.strip() for h in Path(".cluster/hosts").read_text().splitlines()
             if h.strip() and not h.startswith("#")]
    if len(hosts) != 3 or len(set(hosts)) != 3 or "local" in hosts:
        p.error("Se necesitan tres Macs remotas distintas además de la coordinadora")
    for host in hosts:
        validate(host)
    if not benchmark(args, hosts):
        sys.exit("Diferencias de tokens detectadas. Revisá el JSONL antes de comparar velocidades.")


if __name__ == "__main__":
    main()
