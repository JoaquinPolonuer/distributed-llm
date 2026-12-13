"""Run the office agent.

    python3 -m nodeagent                       uses ~/.office-ai/config.json (written by the installer)
    python3 -m nodeagent --gateway URL --join TOKEN --once --verbose

Loop: read the Mac, apply the owner policy, send a heartbeat, sleep. If the
gateway is unreachable (not on the office network) it offers nothing and
retries with backoff, up to a minute. It never stores prompts or answers:
inference runs in separate `elastic.worker` processes that the coordinator
starts over SSH.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from . import probes
from .client import GatewayClient, Unreachable, node_identity, send, ssh_destination
from .policy import OwnerPolicy, Rules

STATE = Path.home() / ".office-ai"
log = logging.getLogger("nodeagent")


def load_settings(args) -> tuple[str, str]:
    config = {}
    path = args.config
    if path.exists():
        config = json.loads(path.read_text())
    gateway = args.gateway or config.get("gateway")
    token = args.join or config.get("join_token")
    if not gateway or not token:
        raise SystemExit("Faltan --gateway y --join (o ~/.office-ai/config.json)")
    return gateway, token


def report(node_id: str, label: str, decision, reading) -> dict:
    return dict(node_id=node_id, host=ssh_destination(), label=label,
                memory_bytes=decision.memory_bytes, offer=decision.offer,
                info=dict(reason=decision.reason, idle_s=reading.idle_s, on_ac=reading.on_ac,
                          battery_pct=reading.battery_pct, throttled=reading.throttled,
                          total_gb=round((reading.total_bytes or 0) / 2**30, 1)))


REJECTED_RETRY_S = 600.0  # after a 401: the token was revoked or mistyped


def run(client: GatewayClient, policy: OwnerPolicy, node_id: str, label: str, *, once=False,
        sleep=time.sleep, read=probes.read) -> None:
    backoff = 2.0
    while True:
        reading = read()
        decision = policy.decide(reading)
        try:
            answer = send(client, report(node_id, label, decision, reading))
            log.info("%s %.1f GiB (%s) -> %s %s", decision.offer,
                     decision.memory_bytes / 2**30, decision.reason, answer.get("role"),
                     answer.get("layers") or "")
            interval, backoff = float(answer.get("heartbeat_s", 2.0)), 2.0
        except Unreachable as exc:
            log.info("gateway fuera de alcance (%s); reintento en %.0f s", exc, backoff)
            interval, backoff = backoff, min(backoff * 2, 60.0)
        except PermissionError as exc:
            if once:
                raise  # the installer reports a wrong join token right away
            # launchd would restart a process that exits in a tight loop: wait instead.
            log.warning("%s; reintento en %.0f s", exc, REJECTED_RETRY_S)
            interval = REJECTED_RETRY_S
        if once:
            return
        sleep(interval)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python3 -m nodeagent", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=STATE / "config.json")
    p.add_argument("--gateway", help="http://coordinadora.local:8000")
    p.add_argument("--join", help="token de unión del gateway")
    p.add_argument("--label", help="nombre visible, por ejemplo 'MacBook de Ana'")
    p.add_argument("--idle-after", type=float, default=300.0)
    p.add_argument("--allow-battery", action="store_true")
    p.add_argument("--once", action="store_true", help="un solo heartbeat (prueba)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose or args.once else logging.WARNING,
                        format="%(asctime)s %(message)s")
    gateway, token = load_settings(args)
    import socket
    label = args.label or socket.gethostname().split(".")[0]
    policy = OwnerPolicy(Rules(idle_after_s=args.idle_after, allow_battery=args.allow_battery))
    try:
        run(GatewayClient(gateway, token), policy, node_identity(STATE), label, once=args.once)
    except PermissionError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
