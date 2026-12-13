"""Failover on real MLX, on one Mac: kill a stage mid-answer, check the answer.

    uv run --frozen python -m gateway.smoke
    uv run --frozen python -m gateway.smoke --model mlx-community/Qwen2.5-1.5B-Instruct-4bit

The pool is this Mac: the coordinator plus four local worker processes, sized
so the plan uses three stages and keeps one spare. The script answers the
same prompt three ways and compares token ids:

1. the full model in one process (mlx_lm), as the reference;
2. through the gateway runner with no failure;
3. through the HTTP API while killing the last stage's worker after a few
   tokens, so the spare must take its layers and the answer must resume.

A resumed answer re-reads prompt + committed tokens in one batch, and that
sums floats in a different order than decoding them one by one, which can flip
a near tie in a 4-bit model: mlx_lm alone does the same. So the failover answer
is checked against the full model continuing from the same committed tokens.

Exit status 0 only if (1) and (2) are identical, the failover answer keeps the
reference up to the failover and then matches the full model's continuation,
and exactly one failover happened.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from .audit import AuditLog
from .auth import KeyStore, Limits, Team, digest
from .membership import Membership
from .mlx_engine import LocalShards, MlxFactory, MlxTokenizer, spec_for
from .runner import Runner, RunnerConfig
from .server import make_server
from .service import Gateway, Settings
from .sessions import Session, Status, TextAssembler

PROMPT = "Contá en tres oraciones por qué conviene usar las Macs de la oficina para IA."


def reference(folder, prompt_ids, limit, eos):
    from elastic.__main__ import reference as full_model
    return full_model(folder, prompt_ids, limit, eos)


def build(folder: Path, stage_layers: int):
    shards = LocalShards(folder)
    spec = spec_for(folder.name, shards)
    # Memory that fits `stage_layers` layers (plus the head on stage 0) and no more.
    memory = int((stage_layers * spec.layer_bytes + spec.head_bytes) / (1 - spec.headroom)) + 1
    membership = Membership()
    membership.add_static("coordinator", "local", memory, "coordinadora")
    for i in range(1, 5):
        membership.add_static(f"local{i}", "local", memory, f"proceso {i}")
    factory = MlxFactory(spec, shards, coordinator="coordinator")
    runner = Runner([factory], membership, RunnerConfig(coordinator="coordinator",
                                                        step_timeout_s=60))
    return runner, MlxTokenizer(folder, shards.config["eos_token_id"])


def kill_last_stage(runner) -> str:
    engine = runner.engine
    victim = engine.remotes[-1]
    victim.process.kill()
    return victim.node


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--kill-after", type=int, default=12, help="tokens before killing a stage")
    args = p.parse_args(argv)

    from elastic.checkpoint import resolve
    folder = resolve(args.model)
    config = json.loads((folder / "config.json").read_text())
    layers = config["num_hidden_layers"]
    runner, tokenizer = build(folder, stage_layers=-(-layers // 3) + 1)
    prompt = tokenizer.encode_chat([{"role": "user", "content": PROMPT}])
    eos = tokenizer.eos_ids

    expected = reference(folder, prompt, args.max_tokens, eos)
    print(f"Referencia (modelo completo): {len(expected)} tokens", file=sys.stderr)

    started = time.monotonic()
    runner.prepare()
    print(f"Plan: {runner.plan.describe()}  (carga {time.monotonic() - started:.1f} s)",
          file=sys.stderr)
    plain = Session(team="smoke", priority=0, model="auto", prompt_ids=prompt,
                    max_tokens=args.max_tokens, eos_ids=eos,
                    assembler=TextAssembler(tokenizer.decode))
    runner.run(plain)
    ok_plain = plain.status is Status.DONE and plain.committed == expected
    print(f"Sin fallas: {'IGUAL' if ok_plain else 'DISTINTO'} ({plain.status.value})",
          file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmp:
        gateway = Gateway(keys=KeyStore([Team("smoke", digest("sk-smoke"), priority=0)]),
                          limits=Limits(), audit=AuditLog(Path(tmp) / "audit.jsonl"),
                          runner=runner, membership=runner.membership, tokenizer=tokenizer,
                          settings=Settings(default_max_tokens=args.max_tokens))
        gateway.start(warm=False)
        server = make_server(gateway, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        body = json.dumps({"model": "auto", "stream": True,
                           "messages": [{"role": "user", "content": PROMPT}]}).encode()
        request = urllib.request.Request(url, data=body, headers={
            "Authorization": "Bearer sk-smoke", "Content-Type": "application/json"})
        chunks, killed, final, comments = 0, None, None, []
        stream_start = time.monotonic()
        with urllib.request.urlopen(request, timeout=600) as response:
            for raw in response:
                line = raw.decode().strip()
                if line.startswith(":"):
                    comments.append(line)
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    print(f"Error del gateway: {event['error']}", file=sys.stderr)
                    break
                final = event
                if event["choices"][0]["delta"].get("content"):
                    chunks += 1
                    if chunks == args.kill_after and killed is None:
                        killed = kill_last_stage(runner)
                        print(f"Maté la etapa de {killed} después de {chunks} fragmentos",
                              file=sys.stderr)
        elapsed = time.monotonic() - stream_start
        server.shutdown()
        gateway.stop()

    session = gateway.sessions.recent(1)[0]
    failovers = final.get("office", {}).get("failovers", []) if final else []
    # What the full model answers when it resumes from the same committed tokens.
    at = failovers[0]["at_token"] if failovers else len(expected)
    resumed = expected[:at] + reference(folder, prompt + expected[:at], args.max_tokens - at, eos) \
        if at < len(expected) else expected
    same = session.committed == resumed
    ok_failover = session.status is Status.DONE and same and len(failovers) == 1
    print(f"Con una etapa caída: {'IGUAL' if same else 'DISTINTO'} al modelo completo retomando "
          f"en el token {at} (desde cero: "
          f"{'IGUAL' if session.committed == expected else 'DISTINTO'}), "
          f"failovers {failovers}, {elapsed:.1f} s en total, avisos {sorted(set(comments))}",
          file=sys.stderr)
    print(json.dumps(dict(plain_identical=ok_plain, failover_identical=ok_failover,
                          failovers=failovers, killed=killed, tokens=len(expected),
                          stream_s=round(elapsed, 2))))
    return 0 if ok_plain and ok_failover else 1


if __name__ == "__main__":
    raise SystemExit(main())
