"""Offline, paired Qwen2.5 benchmark. Only the drafter changes its layers."""
import argparse
import json
import random
import tempfile
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter, sleep

from mlx_lm.utils import load_tokenizer

from .ab import DRAFTS, PROMPTS
from .adaptive import Policy, adaptive_decode, configure
from .checkpoint import prepare
from .cluster import worker
from .model import loaded_stage
from .speculative import Dedicated, Pipeline, decode

DEV = {
    "dev_code": "Write a Python function that returns the sum of even integers in a list. Code only.",
    "dev_explain": "Explicá en dos frases por qué hay estaciones del año.",
    "dev_series": "Continuá la lista hasta 20, separados por comas: 1, 2, 3, 4,",
}
TEST = {
    **PROMPTS,
    "logica": "Si todas las rosas son flores y algunas flores son rojas, ¿todas las rosas son rojas? Explicá por qué.",
    "sql": "Write only SQL to list customer_id and total spent from orders(customer_id, amount), highest total first.",
    "texto": "Explicá con un ejemplo breve qué es una caché y por qué acelera una computadora.",
    "json": "Devolvé solo un JSON con una lista de tres objetos. Cada objeto debe tener ciudad y país.",
    "relato": "Escribí el comienzo de un cuento corto sobre una ciudad donde cada día dura una hora.",
    "serie": "Write the first twelve squares as equations, one per line, starting with 1 * 1 = 1.",
}
METHODS = ("solo", "greedy", "serial", "branches", "adaptive", "original_route", "mixed")


class DelayedPipeline(Pipeline):
    """Controlled overlap experiment. Add time to target decode only, never prefill."""

    def __init__(self, stages, seconds):
        super().__init__(stages)
        self.seconds = seconds

    def forward(self, ids, pos, **kwargs):
        if pos > 0:
            sleep(self.seconds)
        return super().forward(ids, pos, **kwargs)


def model_path(size):
    name = f"Qwen2.5-{size}B-Instruct-4bit"
    cache = Path.home()/".cache"/"huggingface"/"hub"/f"models--mlx-community--{name}"
    for path in (Path(".cluster/models")/name, cache/"snapshots"/DRAFTS[size]):
        if (path/"model.safetensors").is_file():
            return path
    raise FileNotFoundError(f"Falta una copia local de {name}")


def setup(stack, target_dir, draft_dir):
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        if (target_dir/filename).read_bytes() != (draft_dir/filename).read_bytes():
            raise ValueError(f"Tokenizadores incompatibles: {filename}")
    root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=".cluster")))
    cfg, _, parts = prepare(target_dir, 3, sizes=[7, 12, 9], cache=root)
    dc, _, small = prepare(draft_dir, 1, cache=root)
    if cfg["eos_token_id"] != dc["eos_token_id"] or dc["num_hidden_layers"] != 24:
        raise ValueError("Se necesitan Qwen2.5 1.5B y 0.5B con el mismo EOS")
    tokenizer = load_tokenizer(target_dir, eos_token_ids=cfg["eos_token_id"])
    solo = stack.enter_context(loaded_stage(prepare(target_dir, 1, cache=root)[2][0]))
    stages = [stack.enter_context(loaded_stage(parts[0]))]
    for rank in (1, 2):
        stages.append(stack.enter_context(worker("local", parts[rank], rank, cfg["hidden_size"],
                                                 rank == 2, "blocks")))
    drafter = stack.enter_context(worker("local", small[0], 0, dc["hidden_size"], True, "draft"))
    return Pipeline([solo]), Pipeline(stages), Dedicated(drafter), tokenizer


def run_one(solo, target, draft, eos, prompt, limit, method, best):
    policy = (best if method == "mixed" else replace(best, omit=-1, repeat=-1)
              if method == "original_route" else Policy())
    # Configure outside inference for all draft modes. The outer timer charges
    # their actual switch cost and any late worker drain to each request.
    start = perf_counter()
    if method not in ("solo", "greedy"):
        configure(draft, policy)
    prepared = perf_counter()
    if method in ("solo", "greedy"):
        row = decode(solo if method == "solo" else target, None, prompt, eos, limit, 0)
    elif method in ("serial", "branches"):
        row = decode(target, draft, prompt, eos, limit, 4, mode=method)
    elif method in ("adaptive", "original_route", "mixed"):
        row = adaptive_decode(target, draft, prompt, eos, limit, policy)
    else:
        raise ValueError(method)
    seconds = perf_counter()-start
    steps = row["steps"]
    def count(key):
        return sum(s.get(key, 0) for s in steps)
    return dict(method=method, ids=row["ids"], elapsed=seconds,
                decode=row["decode_s"], first=row["first_s"]+prepared-start,
                configure=prepared-start, proposed=count("proposed"), accepted=count("accepted"),
                steps=len(steps), hits=count("hit"), fallback=count("fallback"),
                branches=row.get("branches", count("branches")), drain=row.get("drain_s",0))


def evolve(run, record, limit, rng):
    """Elitism with mutation, only on DEV. All entrants exercise nontrivial routes."""
    start = perf_counter()
    reference = {name: run(name, limit, "solo")["ids"] for name in DEV}
    population = [Policy(10,16,4,5,.8), Policy(8,10,2,2,.6),
                  Policy(14,16,3,3,.9), Policy(16,12,5,2,.7)]
    scored = []
    for generation in range(2):
        if generation:
            parents = [item[1] for item in sorted(scored, key=lambda x:x[0])[:2]]
            if not parents:
                raise RuntimeError("Ninguna política reprodujo los tokens de control")
            population = []
            for parent in parents:
                # One offspring changes the route, another the anticipation policy.
                pairs = [a for a in (8,10,12,14,16,18) if a not in (parent.omit, parent.repeat)]
                population.append(replace(parent, repeat=rng.choice(pairs)))
                k = parent.k-1 if parent.k > 2 else 3
                population.append(replace(parent, k=k, branches=min(k+1,parent.branches),
                                          fraction=rng.choice((.5,1.))))
        for p in population:
            rows = [run(name,limit,"mixed",p) for name in DEV]
            valid = all(r["ids"] == reference[key] for key,r in zip(DEV,rows))
            cost = sum(r["elapsed"] for r in rows)
            record(dict(phase="dev",generation=generation,policy=asdict(p),cost=cost,
                        valid=valid,details=rows))
            print(f"Gen {generation} {p}  {cost:.3f}s  idéntico={valid}",flush=True)
            if valid:
                scored.append((cost,p))
    best = min(scored,key=lambda x:x[0])[1]
    record(dict(phase="selection",policy=asdict(best),seconds=perf_counter()-start))
    return best


def benchmark(args, stack, record):
    solo, target, draft, tokenizer = setup(stack, args.target, args.draft)
    if args.delay_ms:
        target = DelayedPipeline(target.stages, args.delay_ms / 1000)
    prompts = {name: tokenizer.apply_chat_template(
        [{"role":"user","content":s}],tokenize=True,return_dict=False,add_generation_prompt=True)
        for name,s in {**DEV,**TEST}.items()}
    assert len(set(map(tuple,prompts.values()))) == len(DEV)+len(TEST)
    def run(name,limit,method,policy=Policy()):
        return run_one(solo,target,draft,tokenizer.eos_token_ids,prompts[name],limit,method,policy)
    print("Calentando motores locales",flush=True)
    for method in METHODS:
        run("dev_code",12,method,Policy(10,16))
    rng = random.Random(args.seed)
    if args.freeze:
        prior = [json.loads(line) for line in args.freeze.read_text().splitlines()]
        selection, = [r for r in prior if r["phase"] == "selection"]
        best = Policy(**selection["policy"])
        record(dict(phase="selection",policy=asdict(best),frozen=True,seconds=0))
    else:
        best = evolve(run,record,min(24,args.tokens),rng)
    print("Seleccionada",best,flush=True)
    for method in METHODS:
        run("dev_explain",12,method,best)
    valid = True
    reference = {}
    for trial in range(args.repeats):
        for i,name in enumerate(TEST):
            offset = (trial*3+i)%len(METHODS)
            order = METHODS[offset:] + METHODS[:offset]
            if trial%2:
                order = order[::-1]
            results = [run(name,args.tokens,m,best) for m in order]
            truth = next(r["ids"] for r in results if r["method"]=="solo")
            for row in results:
                match = row["ids"] == reference.setdefault(name,truth)
                valid &= match
                record(dict(phase="test",trial=trial,prompt=name,match=match,**row))
            print(trial+1, name, len(truth), "tokens", " ".join(
                f"{r['method']}={r['elapsed']:.3f}" for r in results),flush=True)
    if not valid:
        raise SystemExit("Hubo diferencias de tokens. Revisar los resultados antes de interpretar tiempos.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path)
    p.add_argument("--draft",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tokens",type=int,default=32)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--seed",type=int,default=20261213)
    p.add_argument("--delay-ms",type=float,default=0,help="Artificial delay per split target decode pass")
    p.add_argument("--freeze",type=Path,help="Use the policy selected in this previous JSONL")
    args = p.parse_args()
    if not 4 <= args.tokens <= 256 or args.repeats<1 or not 0 <= args.delay_ms <= 1000:
        p.error("Revisá --tokens (4–256), --repeats (positivo) y --delay-ms (0–1000)")
    args.target = args.target or model_path("1.5")
    args.draft = args.draft or model_path("0.5")
    Path(".cluster").mkdir(exist_ok=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f, ExitStack() as stack:
        def record(row):
            print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
        record(dict(phase="setup",messages={**DEV,**TEST},max_tokens=args.tokens,
                    repeats=args.repeats,seed=args.seed,methods=METHODS,delay_ms=args.delay_ms))
        benchmark(args,stack,record)


if __name__ == "__main__":
    main()
