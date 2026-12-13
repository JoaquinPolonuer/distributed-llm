"""Compare serial drafting and one-step lookahead on the same four Macs."""
import argparse
import hashlib
import json
from pathlib import Path

from mlx_lm.utils import load_tokenizer

from .ab import PROMPTS, draft_folder, draft_pipeline, target_pipeline
from .cluster import validate
from .hub import layout
from .speculative import decode

MODES = ("serial", "one", "branches")


def run(hosts, output, repeats=3, k=4, modes=MODES):
    folder, cfg, _, _ = layout("qwen72", hosts)
    tokenizer = load_tokenizer(folder, eos_token_ids=cfg["eos_token_id"])
    prompts = {name: tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, return_dict=False,
        add_generation_prompt=True) for name, prompt in PROMPTS.items()}
    model = draft_folder("1.5", folder)
    eos = tokenizer.eos_token_ids
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Cargando 72B en tres Macs y 1.5B en la cuarta", flush=True)
    with (
        target_pipeline("A", hosts) as (target, layers),
        draft_pipeline("A", hosts, model) as (draft, _),
    ):
        def generate(ids, mode, limit, trace=False):
            greedy = mode == "greedy"
            return decode(target, None if greedy else draft, ids, eos, limit,
                          0 if greedy else k, mode="serial" if greedy else mode, trace=trace)

        # Rotate the selected modes to balance their run order across trials.
        print("Calentando", flush=True)
        for mode in ("greedy", *modes):
            generate(next(iter(prompts.values())), mode, k+4)
        truth = {}
        valid = True
        for trial in range(-1, repeats):
            for i, (name, ids) in enumerate(prompts.items()):
                offset = (trial + i) % len(modes)
                order = ("greedy",) if trial < 0 else modes[offset:] + modes[:offset]
                for mode in order:
                    row = generate(ids, mode, 48, trace=True)
                    if trial < 0:
                        truth[name] = row["ids"]
                    match = row["ids"] == truth[name]
                    valid &= match
                    steps = row["steps"]
                    hits = sum(s["hit"] for s in steps)
                    ready = sum(s["ready"] for s in steps)
                    opportunities = sum(s["proposed"] > 0 for s in steps[1:])
                    tps = (len(row["ids"])-1) / row["decode_s"] if steps else 0
                    row.update(prompt=name, prompt_hash=hashlib.sha256(str(ids).encode()).hexdigest(),
                               mode=mode, modes=modes, repeats=repeats, trial=trial,
                               k=k if trial >= 0 else 0, target_layers=layers,
                               draft="1.5" if trial >= 0 else None, target="qwen72",
                               match=match, tps=tps, hits=hits, ready_hits=ready,
                               opportunities=opportunities)
                    with output.open("a") as f:
                        print(json.dumps(row), file=f)
                    print(f"{trial+1} {name} {mode}  {tps:.2f} tok/s  "
                          f"listas {ready}/{opportunities}  usadas {hits}  idéntico={match}",
                          flush=True)
        if not valid:
            raise SystemExit("Diferencias con greedy. Revisá las mediciones.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--k", type=int, choices=range(1, 9), default=4)
    p.add_argument("--mode", nargs="+", choices=(*MODES, "adaptive"), default=MODES,
                   help="Modos para comparar con greedy. Por defecto: serial one branches")
    p.add_argument("--output", type=Path, default=Path(".cluster/ssd.jsonl"))
    args = p.parse_args()
    if len(set(args.mode)) != len(args.mode):
        p.error("Cada modo debe aparecer una sola vez")
    hosts = [h.strip() for h in Path(".cluster/hosts").read_text().splitlines()
             if h.strip() and not h.strip().startswith("#")]
    if len(hosts) != 3 or len(set(hosts)) != 3 or "local" in hosts or args.repeats < 1:
        p.error("Se necesitan tres Macs remotas distintas y repeticiones positivas")
    for host in hosts:
        validate(host)
    run(hosts, args.output, args.repeats, args.k, args.mode)


if __name__ == "__main__":
    main()
