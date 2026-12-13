"""Heartbeats to the gateway. The gateway answers with this Mac's role."""
from __future__ import annotations

import getpass
import json
import socket
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def node_identity(state_dir: Path) -> str:
    """A stable id for this Mac, created on first run."""
    path = state_dir / "node_id"
    if path.exists():
        return path.read_text().strip()
    state_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname().split(".")[0].lower()
    node_id = f"{host}-{uuid.uuid4().hex[:6]}"
    path.write_text(node_id)
    return node_id


def ssh_destination() -> str:
    """How the coordinator reaches this Mac: user@hostname.local (Bonjour)."""
    host = socket.gethostname()
    if not host.endswith(".local"):
        host = host.split(".")[0] + ".local"
    return f"{getpass.getuser()}@{host}"


class GatewayClient:
    def __init__(self, url: str, join_token: str, *, timeout: float = 5.0):
        self.url = url.rstrip("/")
        self._token = join_token
        self.timeout = timeout

    def heartbeat(self, report: dict) -> dict:
        request = urllib.request.Request(
            self.url + "/v1/agent/heartbeat", data=json.dumps(report).encode(), method="POST",
            headers={"Authorization": f"Bearer {self._token}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())


class Unreachable(Exception):
    """Not on the office network, or the gateway is down."""


def send(client: GatewayClient, report: dict) -> dict:
    try:
        return client.heartbeat(report)
    except urllib.error.HTTPError as err:
        if err.code == 401:
            raise PermissionError("El gateway rechazó el token de unión") from err
        raise Unreachable(f"HTTP {err.code}") from err
    except (urllib.error.URLError, OSError, ValueError) as err:
        raise Unreachable(str(err)) from err
