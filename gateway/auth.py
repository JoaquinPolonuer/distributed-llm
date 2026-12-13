"""Team API keys, request rate limits and daily token quotas.

Keys are never stored. The key file holds `sha256(key)` per team, so a leaked
file does not leak working keys. Lookups compare digests in constant time.
A team sets the limits of everyone in it; its own key (for services) is
optional. People's keys live in `gateway.people`.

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
from dataclasses import asdict, dataclass
from pathlib import Path

from .ledger import next_day

KEY_PREFIX = "sk-office-"
NAME_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")


class AuthError(Exception):
    """The caller is not who it claims to be (HTTP 401)."""


class Forbidden(Exception):
    """The team exists but may not do this (HTTP 403)."""


class NotFound(Exception):
    """An admin action names a person or Mac that does not exist (HTTP 404)."""


class QuotaExceeded(Exception):
    """Rate limit or daily quota reached (HTTP 429). `retry_after` is seconds."""

    def __init__(self, message, retry_after):
        super().__init__(message)
        self.retry_after = retry_after


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(24)


def valid_team_name(name: object) -> bool:
    return isinstance(name, str) and bool(name) and set(name) <= NAME_CHARS and len(name) <= 32


def bearer_digest(authorization: str | None) -> str:
    """`Authorization: Bearer <key>` -> sha256(key), or AuthError."""
    if not authorization or authorization[:7].lower() != "bearer ":
        raise AuthError("Missing bearer API key")
    key = authorization[7:].strip()
    if not key:
        raise AuthError("Missing bearer API key")
    return digest(key)


@dataclass(frozen=True)
class Team:
    name: str
    key_sha256: str  # "" = no team key: only its people's keys work
    priority: int = 1  # 0 = interactive (served first), higher = batch
    requests_per_minute: int = 60
    tokens_per_day: int = 500_000
    models: tuple[str, ...] = ()  # empty = every model
    # Longest answer one request may ask for (0 = the gateway's limit). The gateway
    # answers one request at a time, so a long one makes everyone else wait.
    max_tokens: int = 0

    def __post_init__(self):
        if not valid_team_name(self.name):
            raise ValueError(f"Nombre de equipo inválido: {self.name!r}")
        if self.key_sha256 and len(self.key_sha256) != 64:
            raise ValueError("key_sha256 debe ser un SHA-256 en hexadecimal")
        if (self.priority < 0 or self.requests_per_minute < 1 or self.tokens_per_day < 1
                or self.max_tokens < 0):
            raise ValueError("Prioridad y límites deben ser positivos")

    def answer_limit(self, requested: int) -> int:
        """The tokens a request of this team may generate."""
        return min(requested, self.max_tokens) if self.max_tokens else requested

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

    def team(self, name: str) -> Team:
        """The team called `name`; an unlisted team gets the default limits."""
        found = next((t for t in self._teams if t.name == name), None)
        return found or Team(name, "")

    def find(self, presented_sha256: str) -> Team | None:
        """The team whose key has this digest, or None."""
        found = None
        # Check every team so the time taken does not reveal which one matched.
        for team in self._teams:
            if team.key_sha256 and hmac.compare_digest(presented_sha256, team.key_sha256):
                found = team
        return found

    def authenticate(self, authorization: str | None) -> Team:
        """`Authorization: Bearer <key>` -> Team, or AuthError."""
        found = self.find(bearer_digest(authorization))
        if found is None:
            raise AuthError("Invalid API key")
        return found


class Limits:
    """Per-team sliding-window request rate and a daily token budget.

    `admit` is called when a request arrives, with what the team spent today
    (from the ledger, so a restart does not reset the budget). Thread-safe.
    `clock` is wall time (for the day), `monotonic` for the window; both are
    injectable for tests.
    """

    def __init__(self, *, clock=time.time, monotonic=time.monotonic):
        self._clock = clock
        self._monotonic = monotonic
        self._requests: dict[str, deque] = {}  # team -> monotonic times of the last minute
        self._lock = threading.Lock()

    def admit(self, team: Team, spent_today: int) -> None:
        now = self._monotonic()
        with self._lock:
            window = self._requests.setdefault(team.name, deque())
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) >= team.requests_per_minute:
                retry = 60 - (now - window[0])
                raise QuotaExceeded("Rate limit reached for this team", max(1, round(retry)))
            if spent_today >= team.tokens_per_day:
                wall = self._clock()
                raise QuotaExceeded("Daily token quota reached for this team",
                                    max(1, round(next_day(wall) - wall)))
            window.append(now)

    def requests_last_minute(self) -> dict[str, int]:
        now = self._monotonic()
        with self._lock:
            return {name: sum(1 for t in w if now - t < 60) for name, w in self._requests.items()}
