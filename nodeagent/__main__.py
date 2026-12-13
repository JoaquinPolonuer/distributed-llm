"""Run the office agent.

    python3 -m nodeagent                       uses ~/.office-ai/config.json (written by the installer)
    python3 -m nodeagent --gateway URL --join TOKEN --once --verbose

Loop: read the Mac, apply the owner policy, send a heartbeat, sleep. If the
gateway is unreachable (not on the office network) it offers nothing and
retries with backoff, up to a minute. It never stores prompts or answers:
inference runs in separate `elastic.worker` processes that the coordinator
starts over SSH.

The heartbeat names the Mac's owner and carries a secret this agent made for
its Mac (the gateway binds its hash on first contact). Once an admin approves
the owner, the next answer carries their personal key, which the agent keeps
in its config (mode 600) and uses for the owner's local AI endpoint,
http://127.0.0.1:8642/v1 (`nodeagent.proxy`). So turning the Mac on both lends
it to the office and gives its owner AI. An agent that lost its key says so
and gets a new one by proving the same secret.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path

from . import probes
from . import proxy
from .client import GatewayClient, Unreachable, node_identity, send, ssh_destination
from .policy import OwnerPolicy, Rules

STATE = Path.home() / ".office-ai"
log = logging.getLogger("nodeagent")


class Config:
    """~/.office-ai/config.json: gateway, join token, owner and personal key. Mode 600."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def load(self, *, strict: bool = False) -> dict:
        """The config, or {} if missing. Unreadable JSON: {} (or ValueError if `strict`)."""
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}
        except ValueError:
            if strict:
                raise
            return {}

    def update(self, **values) -> None:
        """Merge `values` and replace the file atomically, readable only by its owner."""
        with self._lock:
            data = {**self.load(strict=True), **values}  # never overwrite what it can't read
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(data, f)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)

    def node_secret(self) -> str:
        """This Mac's secret, made on first use. It proves heartbeats come from this Mac."""
        secret = self.load().get("node_secret")
        if not secret:
            secret = secrets.token_urlsafe(32)
            self.update(node_secret=secret)
        return secret


def load_settings(args) -> tuple[str, str]:
    config = Config(args.config).load()
    gateway = args.gateway or config.get("gateway")
    token = args.join or config.get("join_token")
    if not gateway or not token:
        raise SystemExit("Faltan --gateway y --join (o ~/.office-ai/config.json)")
    return gateway, token


def report(node_id: str, label: str, decision, reading, owner: str | None = None,
           credentials: proxy.Credentials | None = None) -> dict:
    keys = {} if credentials is None else dict(node_secret=credentials.node_secret,
                                               has_key=bool(credentials.key))
    return dict(node_id=node_id, host=ssh_destination(), label=label, owner=owner, **keys,
                memory_bytes=decision.memory_bytes, offer=decision.offer,
                info=dict(reason=decision.reason, idle_s=reading.idle_s, on_ac=reading.on_ac,
                          battery_pct=reading.battery_pct, throttled=reading.throttled,
                          total_gb=round((reading.total_bytes or 0) / 2**30, 1)))


REJECTED_RETRY_S = 600.0  # after a 401: the token was revoked or mistyped


def run(client: GatewayClient, policy: OwnerPolicy, node_id: str, label: str, *, once=False,
        sleep=time.sleep, read=probes.read, owner: str | None = None,
        credentials: proxy.Credentials | None = None) -> None:
    backoff = 2.0
    status = None
    while True:
        reading = read()
        decision = policy.decide(reading)
        try:
            answer = send(client, report(node_id, label, decision, reading, owner, credentials))
            interval, backoff = float(answer.get("heartbeat_s", 2.0)), 2.0
            log.info("%s %.1f GiB (%s) -> %s %s", decision.offer,
                     decision.memory_bytes / 2**30, decision.reason, answer.get("role"),
                     answer.get("layers") or "")
            if answer.get("person_status") != status:
                status = answer.get("person_status")
                if status == "pending":
                    log.warning("esperando que un administrador apruebe a %s en el panel", owner)
            _store_key(answer.get("personal_key"), credentials)
        except Unreachable as exc:
            if once:
                raise  # the installer must not say "Listo" if the gateway did not answer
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


def _store_key(key: str | None, credentials: proxy.Credentials | None) -> None:
    if not key or credentials is None:
        return
    try:
        credentials.save(key)
    except (OSError, ValueError) as exc:
        # Not a rejected token: the next heartbeat says has_key=false and gets another.
        log.error("no se pudo guardar la clave personal: %s", exc)
        return
    log.warning("clave personal recibida y guardada")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python3 -m nodeagent", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=STATE / "config.json")
    p.add_argument("--gateway", help="http://coordinadora.local:8000")
    p.add_argument("--join", help="token de unión del gateway")
    p.add_argument("--label", help="nombre visible, por ejemplo 'MacBook de Ana'")
    p.add_argument("--owner", help="nombre de la persona dueña de esta Mac")
    p.add_argument("--port", type=int, help=f"endpoint local (por defecto {proxy.DEFAULT_PORT}; "
                                             "0 lo desactiva)")
    p.add_argument("--idle-after", type=float, default=300.0)
    p.add_argument("--allow-battery", action="store_true")
    p.add_argument("--once", action="store_true", help="un solo heartbeat (prueba)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose or args.once else logging.WARNING,
                        format="%(asctime)s %(message)s")
    gateway, token = load_settings(args)
    import socket
    config = Config(args.config)
    settings = config.load()
    label = args.label or settings.get("label") or socket.gethostname().split(".")[0]
    owner = args.owner or settings.get("owner")
    port = args.port if args.port is not None else settings.get("local_port", proxy.DEFAULT_PORT)
    credentials = proxy.Credentials(config)
    if port and not args.once:
        try:
            proxy.serve(gateway, credentials, port=int(port))
            log.warning("IA de esta Mac en http://127.0.0.1:%s/v1", port)
        except OSError as exc:  # port taken: lend compute anyway
            log.warning("no se pudo abrir el endpoint local en el puerto %s: %s", port, exc)
    policy = OwnerPolicy(Rules(idle_after_s=args.idle_after, allow_battery=args.allow_battery))
    try:
        run(GatewayClient(gateway, token), policy, node_identity(STATE), label, once=args.once,
            owner=owner, credentials=credentials)
    except PermissionError as exc:
        raise SystemExit(str(exc))
    except Unreachable as exc:
        raise SystemExit(f"El gateway no respondió bien: {exc}")


if __name__ == "__main__":
    main()
