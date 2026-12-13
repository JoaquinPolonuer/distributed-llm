"""Answer prompts on the four Macs and stream events for the stage dashboard.

Same placement as `elastic.ssd` (reparto A): the coordinator plus two Macs
hold the 72B and a dedicated Mac runs the 1.5B drafter. Each prompt is
verified by the 72B exactly as in the benchmarks. Run the dashboard in
another terminal with `python -m dashboard --events <same file>`.
"""
import argparse
import re
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

from .cluster import validate
from .prefix import public_chat_prefix
from .telemetry import Telemetry

# Activity lanes of `elastic.ahead.span`: 0-2 are the 72B stages in order, 3 the drafter.
LANES = ("coordinator", "stage1", "stage2", "drafter")


def label(host):
    """Show the SSH alias or host name, never the remote user."""
    return host.rsplit("@", 1)[-1].removesuffix(".local")


def node_hosts(hosts):
    """Node id -> SSH host of the remote Macs in `.cluster/hosts`, same ids as `nodes`."""
    drafter, *stages = hosts
    return {**{f"stage{i}": h for i, h in enumerate(stages, 1)}, "drafter": drafter}


def nodes(hosts, layers):
    """(node id, role, label, layers) in the order the dashboard should list them."""
    drafter, *stages = hosts
    return [("coordinator", "coordinator", "coordinadora", layers[0]),
            *[(f"stage{i}", "target", label(h), layers[i]) for i, h in enumerate(stages, 1)],
            ("drafter", "drafter", label(drafter), None)]


TEAM = re.compile(r"@([\w.-]{1,32})\s+(.+)", re.S)


def split_team(line, default=None):
    """`@ventas ¿cuánto vendimos?` -> ("ventas", "¿cuánto vendimos?"). The team pays."""
    match = TEAM.fullmatch(line.strip())
    return (match[1], match[2].strip()) if match else (default, line.strip())


def encode_chat(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                         add_generation_prompt=True)


def answer(prompt, draft, *, tokenizer, target, telemetry, k, mode, limit, model, team=None):
    from .speculative import decode

    team, prompt = split_team(prompt, team)
    ids = encode_chat(tokenizer, [{"role": "user", "content": prompt}])
    telemetry.request_start(prompt=prompt, k=k if draft else 0,
                            mode=mode if draft else "serial", model=model,
                            prompt_tokens=len(ids), team=team)
    result = decode(target, draft, ids, tokenizer.eos_token_ids, limit, k if draft else 0,
                    mode=mode if draft else "serial", trace=True, on_step=telemetry.on_step)
    telemetry.request_end(result)
    return tokenizer.decode(result["ids"], skip_special_tokens=True)


def exited(process, timeout=2.0):
    """True if the SSH process behind a stage ended, so its Mac left the run."""
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return True


def prompts(args):
    if args.prompt:
        yield args.prompt
        return
    print("Escribí un pedido por línea (@equipo al principio para cargarlo a otro equipo). "
          "Ctrl-D para terminar.", file=sys.stderr)
    for line in sys.stdin:
        if line.strip():
            yield line.strip()


def session(requests, ask, target, draft, telemetry, listed):
    """Answer each prompt with `ask(prompt, draft)`, surviving the drafter leaving.

    A remote 72B stage leaving is fatal because its layers have no other
    copy: mark it down so the screen shows the gap, then re-raise. If only the
    drafter left, the 72B alone gives the same greedy answer, so drop the
    drafter for the rest of the session and repeat that prompt.
    """
    for prompt in requests:
        try:
            yield ask(prompt, draft)
        except (EOFError, OSError, ValueError) as exc:
            # A dropped SSH session shows up as EOF, a reset or broken pipe,
            # or half a JSON reply. Which Mac left decides what happens next.
            lost = False
            for (node, role, name, span), stage in zip(listed[1:], target.stages[1:]):
                if exited(stage.process, 0.5):
                    lost = True
                    telemetry.node(node, "down", role=role, label=name, layers=span)
            if lost or draft is None or not exited(draft.process):
                raise
            print(f"Se perdió el drafter ({exc}). Sigue el 72B solo.", file=sys.stderr)
            telemetry.node("drafter", "down", role="drafter", label=listed[-1][2])
            draft = None
            yield ask(prompt, None)


def run(args, hosts):
    from mlx_lm.utils import load_tokenizer
    from .ab import draft_folder, draft_pipeline, target_pipeline
    from .hub import layout

    folder, cfg, _, _ = layout("qwen72", hosts)
    tokenizer = load_tokenizer(folder, eos_token_ids=cfg["eos_token_id"])
    text = partial(tokenizer.decode, skip_special_tokens=True)
    with Telemetry(args.telemetry, lambda t: text([t]), LANES, decode=text) as telemetry, \
            ExitStack() as stack:
        # Layer ranges are known before loading. Announce every Mac as joining.
        listed = nodes(hosts, [(0, 21), (21, 54), (54, 80)])
        for node, role, name, layers in listed:
            telemetry.node(node, "joining", role=role, label=name, layers=layers)
        try:
            target, layers = stack.enter_context(target_pipeline("A", hosts))
            if args.prefix_cache:
                target.set_public_prefix(public_chat_prefix(partial(encode_chat, tokenizer)))
                target.prime_public_prefix()
            # zip stops at the three 72B stages. The drafter is the last entry.
            for (node, role, name, _), span in zip(listed, layers):
                telemetry.node(node, "up", role=role, label=name, layers=span)
            draft, _ = stack.enter_context(draft_pipeline("A", hosts, draft_folder("1.5", folder)))
            telemetry.node("drafter", "up", role="drafter", label=listed[-1][2])
            ask = partial(answer, tokenizer=tokenizer, target=target, telemetry=telemetry,
                          k=args.k, mode=args.mode, limit=args.max_tokens, model="qwen72",
                          team=args.team)
            for text in session(prompts(args), ask, target, draft, telemetry, listed):
                print(text, flush=True)
        finally:
            for node, role, name, layers in listed:
                telemetry.node(node, "down", role=role, label=name, layers=layers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?", help="Sin prompt, lee uno por línea de stdin")
    p.add_argument("--k", type=int, choices=range(1, 9), default=4)
    p.add_argument("--mode", choices=("serial", "one", "branches", "adaptive"), default="branches")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True,
                   help="Preparar y reutilizar solo la cabecera pública del chat")
    p.add_argument("--telemetry", type=Path, default=Path(".cluster/live.jsonl"))
    p.add_argument("--team", help="Equipo al que se cargan las respuestas. "
                                  "Un pedido que empieza con @equipo lo cambia para ese pedido")
    args = p.parse_args()
    if args.max_tokens < 2:
        p.error("Se necesitan al menos dos tokens")
    hosts = [h.strip() for h in Path(".cluster/hosts").read_text().splitlines()
             if h.strip() and not h.strip().startswith("#")]
    if len(hosts) != 3 or len(set(hosts)) != 3 or "local" in hosts:
        p.error("Se necesitan tres Macs remotas distintas además de la coordinadora")
    for host in hosts:
        validate(host)
    run(args, hosts)


if __name__ == "__main__":
    main()
