"""Team API keys, request rate limits and daily token quotas.

Keys are never stored. The key file holds `sha256(key)` per team, so a leaked
file does not leak working keys. Lookups compare digests in constant time.

Key file (JSON), created and extended with `python -m gateway keys add`:

    {"teams": [{"name": "ventas", "key_sha256": "...", "priority": 1,
                "requests_per_minute": 30, "tokens_per_day": 200000,
                "models": ["qwen72"]}]}
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

KEY_PREFIX = "sk-office-"
NAME_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")


class AuthError(Exception):
    """The caller is not who it claims to be (HTTP 401)."""


class Forbidden(Exception):
    """The team exists but may not do this (HTTP 403)."""


class QuotaExceeded(Exception):
    """Rate limit or daily quota reached (HTTP 429). `retry_after` is seconds."""

    def __init__(self, message, retry_after):
        super().__init__(message)
        self.retry_after = retry_after


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(24)


@dataclass(frozen=True)
class Team:
    name: str
    key_sha256: str
    priority: int = 1  # 0 = interactive (served first), higher = batch
    requests_per_minute: int = 60
    tokens_per_day: int = 500_000
    models: tuple[str, ...] = ()  # empty = every model

    def __post_init__(self):
        if not self.name or not set(self.name) <= NAME_CHARS or len(self.name) > 32:
            raise ValueError(f"Nombre de equipo inválido: {self.name!r}")
        if len(self.key_sha256) != 64:
            raise ValueError("key_sha256 debe ser un SHA-256 en hexadecimal")
        if self.priority < 0 or self.requests_per_minute < 1 or self.tokens_per_day < 1:
            raise ValueError("Prioridad y límites deben ser positivos")

    def may_use(self, model: str) -> bool:
        return not self.models or model in self.models

    @classmethod
    def from_dict(cls, data: dict) -> "Team":
        data = dict(data)
        data["models"] = tuple(data.get("models", ()))
        return cls(**data)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["models"] = list(self.models)
        return data


class KeyStore:
    """Maps a bearer key to its team. Immutable after load; reload to change."""

    def __init__(self, teams: list[Team]):
        names = [t.name for t in teams]
        if len(set(names)) != len(names):
            raise ValueError("Equipos repetidos en el archivo de claves")
        self._teams = list(teams)

    @classmethod
    def load(cls, path: Path) -> "KeyStore":
        path = Path(path)
        if not path.exists():
            return cls([])
        data = json.loads(path.read_text())
        return cls([Team.from_dict(t) for t in data.get("teams", [])])

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"teams": [t.to_dict() for t in self._teams]}, indent=2))
        tmp.chmod(0o600)
        tmp.replace(path)

    def with_team(self, team: Team) -> "KeyStore":
        """A new store where `team` replaces any team with the same name."""
        return KeyStore([t for t in self._teams if t.name != team.name] + [team])

    @property
    def teams(self) -> list[Team]:
        return list(self._teams)

    def authenticate(self, authorization: str | None) -> Team:
        """`Authorization: Bearer <key>` -> Team, or AuthError."""
        if not authorization or authorization[:7].lower() != "bearer ":
            raise AuthError("Missing bearer API key")
        presented = digest(authorization[len("Bearer "):].strip())
        found = None
        # Check every team so the time taken does not reveal which one matched.
        for team in self._teams:
            if hmac.compare_digest(presented, team.key_sha256):
                found = team
        if found is None:
            raise AuthError("Invalid API key")
        return found


@dataclass
class _Usage:
    requests: deque = field(default_factory=deque)  # monotonic times of the last minute
    day: int = -1
    tokens: int = 0


class Limits:
    """Per-team sliding-window request rate and a daily token budget.

    `admit` is called when a request arrives, `charge` when its tokens are
    known. Thread-safe. `clock` is wall time (for the day), `monotonic` for
    the window; both are injectable for tests.
    """

    def __init__(self, *, clock=time.time, monotonic=time.monotonic):
        self._clock = clock
        self._monotonic = monotonic
        self._usage: dict[str, _Usage] = {}
        self._lock = threading.Lock()

    def _get(self, team: Team) -> _Usage:
        usage = self._usage.setdefault(team.name, _Usage())
        today = int(self._clock() // 86400)
        if usage.day != today:
            usage.day, usage.tokens = today, 0
        return usage

    def admit(self, team: Team) -> None:
        now = self._monotonic()
        with self._lock:
            usage = self._get(team)
            while usage.requests and now - usage.requests[0] >= 60:
                usage.requests.popleft()
            if len(usage.requests) >= team.requests_per_minute:
                retry = 60 - (now - usage.requests[0])
                raise QuotaExceeded("Rate limit reached for this team", max(1, round(retry)))
            if usage.tokens >= team.tokens_per_day:
                raise QuotaExceeded("Daily token quota reached for this team",
                                    86400 - int(self._clock()) % 86400)
            usage.requests.append(now)

    def charge(self, team: Team, tokens: int) -> None:
        with self._lock:
            self._get(team).tokens += max(0, tokens)

    def usage(self) -> dict[str, dict]:
        with self._lock:
            return {name: dict(tokens_today=u.tokens, requests_last_minute=len(u.requests))
                    for name, u in self._usage.items()}
