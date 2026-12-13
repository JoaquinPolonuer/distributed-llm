"""People and their personal API keys.

A person has an id, a name, a team and a key. Only `sha256(key)` is stored,
as for team keys. Usage is counted per person and rolls up to the team,
whose limits (`gateway.auth.Team`) apply to everyone in it.

Keys reach people two ways:

- `python -m gateway people add "Ana Pérez" --team ventas` prints one key once,
  for someone without the agent (a server, a script, a colleague's laptop).
- The node agent of a new Mac reports its owner's name and a secret it made
  for that Mac (only its sha256 is kept, bound on first contact). The gateway
  creates the person, tied to that Mac, as *pending*; once an admin approves
  them (or at once, with approval turned off) the next heartbeat that proves
  the Mac's secret carries the key. The agent keeps it in
  ~/.office-ai/config.json (mode 600) for the employee's local endpoint
  (`nodeagent.proxy`). The join token alone never yields a working key.

States: pending (waits for an admin), active, reissuing (the old key no longer
works; the Mac gets a new one on its next heartbeat), revoked (no key works
until an admin reactivates the person). An agent that lost its key gets a new
one by proving its Mac's secret.
"""
from __future__ import annotations

import hmac
import re
import secrets
import sqlite3
import time
import unicodedata
from dataclasses import dataclass

from .auth import AuthError, digest, new_key
from .ledger import Database

MAX_NAME = 64


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    team: str
    node_id: str | None
    created: float
    revoked: float | None
    reissue: bool
    approved: bool = True

    @property
    def status(self) -> str:
        if self.revoked is not None:
            return "revoked"
        if not self.approved:
            return "pending"
        return "reissuing" if self.reissue else "active"

    def to_dict(self) -> dict:
        return dict(id=self.id, name=self.name, team=self.team, node_id=self.node_id,
                    created=self.created, revoked=self.revoked, status=self.status)


def _slug(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:24] or "persona"


def clean_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Falta el nombre de la persona")
    if any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("Nombre de persona inválido")
    name = " ".join(name.split())
    if len(name) > MAX_NAME:
        raise ValueError("Nombre de persona inválido")
    return name


class People:
    def __init__(self, db: Database, *, clock=time.time):
        self.db = db
        self._clock = clock

    @staticmethod
    def _person(row) -> Person:
        return Person(row["id"], row["name"], row["team"], row["node_id"], row["created"],
                      row["revoked"], bool(row["reissue"]), bool(row["approved"]))

    def _insert(self, name: str, team: str, *, key: str | None, node_id: str | None,
                secret_sha256: str | None, approved: bool) -> Person:
        name = clean_name(name)
        for _ in range(5):
            person_id = f"{_slug(name)}-{secrets.token_hex(2)}"
            try:
                self.db.write(
                    "INSERT INTO people (id, name, team, key_sha256, node_id, created, approved,"
                    " node_secret_sha256) VALUES (?,?,?,?,?,?,?,?)",
                    (person_id, name, team, digest(key) if key else None, node_id,
                     self._clock(), int(approved), secret_sha256))
                return self.get(person_id)
            except sqlite3.IntegrityError:
                if node_id is not None and self.for_node(node_id) is not None:
                    raise ValueError(f"La Mac {node_id} ya tiene una persona") from None
        raise RuntimeError("No se pudo generar un id único")

    def add(self, name: str, team: str) -> tuple[Person, str]:
        """A person without an agent, with a key now. Returns (person, key); the key is not kept."""
        key = new_key()
        return self._insert(name, team, key=key, node_id=None, secret_sha256=None,
                            approved=True), key

    def register_node(self, name: str, team: str, node_id: str, secret_sha256: str, *,
                      approved: bool) -> Person:
        """The owner of a Mac seen for the first time, bound to that Mac's secret.

        Pending unless `approved`; either way the key goes out with `deliver`.
        """
        person = self._insert(name, team, key=None, node_id=node_id,
                              secret_sha256=secret_sha256, approved=approved)
        if approved:
            self.db.write("UPDATE people SET reissue = 1 WHERE id = ?", (person.id,))
        return self.get(person.id)

    def get(self, person_id: str) -> Person | None:
        rows = self.db.query("SELECT * FROM people WHERE id = ?", (person_id,))
        return self._person(rows[0]) if rows else None

    def for_node(self, node_id: str) -> Person | None:
        rows = self.db.query("SELECT * FROM people WHERE node_id = ?", (node_id,))
        return self._person(rows[0]) if rows else None

    def all(self) -> list[Person]:
        return [self._person(r) for r in self.db.query("SELECT * FROM people ORDER BY name")]

    def pending_count(self) -> int:
        return int(self.db.query("SELECT COUNT(*) FROM people WHERE approved = 0")[0][0])

    def by_digest(self, key_sha256: str) -> Person:
        """The active person holding this key, or AuthError.

        The lookup is by an index on the hash of a 192-bit random key: timing
        reveals nothing an attacker can use to build a matching key.
        """
        rows = self.db.query("SELECT * FROM people WHERE key_sha256 = ?", (key_sha256,))
        if not rows:
            raise AuthError("Invalid API key")
        person = self._person(rows[0])
        if person.revoked is not None:
            raise AuthError("This API key was revoked")
        return person

    def revoke(self, person_id: str) -> Person:
        changed = self.db.write("UPDATE people SET revoked = ? WHERE id = ? AND revoked IS NULL",
                                (self._clock(), person_id))
        if not changed and self.get(person_id) is None:
            raise KeyError(person_id)
        return self.get(person_id)

    def rotate(self, person_id: str) -> str:
        """A new key now, returned once (for people without an agent). Re-enables."""
        key = new_key()
        if not self.db.write("UPDATE people SET key_sha256 = ?, revoked = NULL, reissue = 0, "
                             "approved = 1 WHERE id = ?", (digest(key), person_id)):
            raise KeyError(person_id)
        return key

    def approve(self, person_id: str) -> Person:
        """Approve a pending person or reactivate a revoked one: their Mac gets a new key."""
        self._require_agent(person_id)
        self.db.write("UPDATE people SET approved = 1, revoked = NULL, reissue = 1, "
                      "key_sha256 = NULL WHERE id = ?", (person_id,))
        return self.get(person_id)

    def request_reissue(self, person_id: str) -> Person:
        """The old key stops working; the agent of the person's Mac gets a new one."""
        self._require_agent(person_id)
        if not self.db.write("UPDATE people SET key_sha256 = NULL, reissue = 1 "
                             "WHERE id = ? AND revoked IS NULL AND approved = 1", (person_id,)):
            raise ValueError("Solo se reemite la clave de una persona activa; "
                             "a una revocada o pendiente se la reactiva o aprueba")
        return self.get(person_id)

    def _require_agent(self, person_id: str) -> None:
        person = self.get(person_id)
        if person is None:
            raise KeyError(person_id)
        if person.node_id is None:
            raise ValueError("Esta persona no tiene agente: usá `people key` para darle una clave")

    def node_secret_ok(self, person_id: str, secret_sha256: str | None) -> bool:
        rows = self.db.query("SELECT node_secret_sha256 FROM people WHERE id = ?", (person_id,))
        stored = rows[0][0] if rows else None
        return bool(stored and secret_sha256) and hmac.compare_digest(stored, secret_sha256)

    def deliver(self, person_id: str, secret_sha256: str | None, *, has_key: bool) -> str | None:
        """On a heartbeat that proves the Mac's secret: a new key if one is due.

        Due when an admin approved or reissued, or when the agent says it has no
        key (its config was lost). Atomic: only one heartbeat gets it.
        """
        if not self.node_secret_ok(person_id, secret_sha256):
            return None
        key = new_key()
        if self.db.write("UPDATE people SET key_sha256 = ?, reissue = 0 WHERE id = ? "
                         "AND revoked IS NULL AND approved = 1 AND (reissue = 1 OR ? = 0)",
                         (digest(key), person_id, int(has_key))):
            return key
        return None
