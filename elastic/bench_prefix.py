"""Comparar el primer token con y sin reutilizar la plantilla en un Qwen local."""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import median


def benchmark(pipeline, tokenizer, repeats, tokens):
    from .ab import PROMPTS
    from .prefix import public_chat_prefix
    from .speculative import decode

    def encode_chat(messages):
        return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                             add_generation_prompt=True, enable_thinking=False)

    prefix = public_chat_prefix(encode_chat)
    if not prefix:
        raise SystemExit("La plantilla no tiene un prefijo público reutilizable")
    prompts = {name: encode_chat([{"role": "user", "content": text}])
               for name, text in PROMPTS.items()}
    if max(map(len, prompts.values())) + tokens > pipeline.stages[0].args.max_position_embeddings:
        raise SystemExit("La prueba excede el contexto del modelo")

    reference = {}
    # A header evaluated alone can round differently than one inside a full prompt.
    for name, ids in prompts.items():
        pipeline.set_public_prefix(())
        reference[name] = decode(pipeline, None, ids, tokenizer.eos_token_ids, tokens, 0)["ids"]
        pipeline.set_public_prefix(prefix)
        pipeline.prime_public_prefix()
        first = decode(pipeline, None, ids, tokenizer.eos_token_ids, tokens, 0)
        if first["ids"] != reference[name] or pipeline.reused_prefix_tokens != len(prefix):
            raise SystemExit(f"{name}: falló el primer pedido tras preparar la plantilla")

    # Prime both arms with the same, different prompt. Only decode's first_s
    # is timed, so these samples measure warm hits, not the cost of a miss.
    times = {name: {"control": [], "cached": []} for name in prompts}
    names = list(prompts)
    for trial in range(-1, repeats):  # discard the warmup pair for each prompt
        for i, name in enumerate(names):
            primer = prompts[names[i - 1]]
            order = ("control", "cached")
            if trial >= 0 and (trial + i) % 2:
                order = order[::-1]
            for mode in order:
                active = prefix if mode == "cached" else ()
                pipeline.set_public_prefix(active)
                pipeline.forward(primer, 0)
                row = decode(pipeline, None, prompts[name], tokenizer.eos_token_ids, tokens, 0)
                if pipeline.reused_prefix_tokens != len(active):
                    raise SystemExit(f"{name} ({mode}): reutilización de prefijo inesperada")
                if row["ids"] != reference[name]:
                    raise SystemExit(f"{name} ({mode}): los IDs difieren del control sin caché")
                if trial >= 0:
                    times[name][mode].append(row["first_s"] * 1000)

    def metrics(samples):
        baseline, cached = median(samples["control"]), median(samples["cached"])
        return dict(control_ms=round(baseline, 3), cached_ms=round(cached, 3),
                    reduction_pct=round(100 * (1 - cached / baseline), 2))

    pooled = {mode: [t for pair in times.values() for t in pair[mode]]
              for mode in ("control", "cached")}
    return dict(repeats=repeats, max_tokens=tokens, prefix_tokens=len(prefix), ids_match=True,
                median_first_token=metrics(pooled),
                prompts={name: dict(input_tokens=len(prompts[name]),
                                    output_tokens=len(reference[name]),
                                    median_first_token=metrics(pair), first_ms=pair)
                         for name, pair in times.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Directorio local de Qwen MLX pequeño")
    p.add_argument("--repeats", type=int, default=6, help="Pares medidos por consulta")
    p.add_argument("--tokens", type=int, default=16, help="Límite de IDs de salida a cotejar")
    args = p.parse_args()
    model = args.model.expanduser().resolve()
    if args.repeats < 1 or args.tokens < 1:
        p.error("--repeats y --tokens tienen que ser positivos")
    if not (model / "config.json").is_file() or not (model / "tokenizer.json").is_file():
        p.error("Se necesita una copia local con config.json y tokenizer.json")
    size = sum(path.stat().st_size for path in model.glob("model*.safetensors"))
    if not 0 < size <= 2 * 2**30:
        p.error("Esta prueba prepara una copia temporal. Usá pesos locales de hasta 2 GiB")

    from mlx_lm.utils import load_tokenizer

    from .checkpoint import prepare
    from .model import loaded_stage
    from .speculative import Pipeline

    with tempfile.TemporaryDirectory() as tmp:
        cfg, _, paths = prepare(model, 1, cache=Path(tmp))
        tokenizer = load_tokenizer(model, tokenizer_config_extra={"local_files_only": True},
                                   eos_token_ids=cfg["eos_token_id"])
        with loaded_stage(paths[0]) as stage:
            result = benchmark(Pipeline([stage]), tokenizer, args.repeats, args.tokens)
    print(json.dumps(dict(model=model.name, **result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
