"""Persistent usage ledger: what each person spent and what each Mac lent.

One SQLite file (`.cluster/office.db`, mode 600) holds the ledger and the
people of `gateway.people`, so quotas, history and personal keys survive a
gateway restart. Stdlib `sqlite3`, one connection shared by the gateway's
threads behind a lock; WAL lets the `people` command line write while the
gateway runs.

Rows hold metadata only: who, team, model, token counts, status, which Macs
served. Prompt and answer text are never stored.

Days are local days (the office's midnight), so "today" in the panel and the
daily quota match the clock on the wall.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    team TEXT NOT NULL,
    key_sha256 TEXT UNIQUE,         -- NULL while a reissue waits for the agent
    node_id TEXT UNIQUE,            -- the Mac whose agent received the key, if any
    created REAL NOT NULL,
    revoked REAL,                   -- when an admin revoked the key
    reissue INTEGER NOT NULL DEFAULT 0,  -- the Mac's agent gets a new key on its next heartbeat
    approved INTEGER NOT NULL DEFAULT 1, -- 0: a new Mac's owner waits for an admin
    node_secret_sha256 TEXT         -- proves later heartbeats come from the same Mac
);
CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY,
    t REAL NOT NULL,
    person TEXT,
    team TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    charged INTEGER NOT NULL,       -- what counts against the quota
    status TEXT NOT NULL,
    failovers INTEGER NOT NULL,
    served_by TEXT NOT NULL,        -- JSON list of node ids
    seconds REAL,                   -- generation time (queue excluded), for tok/s
    wait_s REAL                     -- time in the queue before generating
);
CREATE INDEX IF NOT EXISTS answers_team_t ON answers (team, t);
CREATE INDEX IF NOT EXISTS answers_person_t ON answers (person, t);
CREATE INDEX IF NOT EXISTS answers_t ON answers (t);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    host TEXT NOT NULL,
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS node_days (
    node TEXT NOT NULL,
    day TEXT NOT NULL,              -- local date, YYYY-MM-DD
    tokens INTEGER NOT NULL DEFAULT 0,
    online_s REAL NOT NULL DEFAULT 0,
    lending_s REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (node, day)
);
"""


# (table, column, declaration) added after the first release, for older files.
MIGRATIONS = [
    ("answers", "seconds", "REAL"),
    ("answers", "wait_s", "REAL"),
    ("people", "approved", "INTEGER NOT NULL DEFAULT 1"),
    ("people", "node_secret_sha256", "TEXT"),
]


def day_start(t: float) -> float:
    """Local midnight at or before `t`."""
    return dt.datetime.fromtimestamp(t).replace(hour=0, minute=0, second=0,
                                                microsecond=0).timestamp()


def next_day(t: float) -> float:
    """The next local midnight after `t`."""
    midnight = dt.datetime.fromtimestamp(day_start(t)) + dt.timedelta(days=1)
    return midnight.timestamp()


def day_key(t: float) -> str:
    return dt.date.fromtimestamp(t).isoformat()


class Database:
    """A thread-safe SQLite connection with the office schema."""

    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Create it private before SQLite opens it: it lists people and usage.
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
            os.chmod(path, 0o600)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10,
                                     isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(SCHEMA)
            for table, column, declaration in MIGRATIONS:
                self._add_column(table, column, declaration)

    def _add_column(self, table: str, column: str, declaration: str) -> None:
        """Files written before a column existed get it. Caller holds the lock."""
        columns = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
        if column in columns:
            return
        try:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc):  # another process added it first
                raise

    def query(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def write(self, sql: str, params=()) -> int:
        """Run one statement in its own transaction. Returns the rows changed."""
        with self._lock:
            with self._transaction():
                return self._conn.execute(sql, params).rowcount

    def write_many(self, statements: list[tuple[str, tuple]]) -> None:
        """Run several statements atomically."""
        with self._lock:
            with self._transaction():
                for sql, params in statements:
                    self._conn.execute(sql, params)

    def _transaction(self):
        conn = self._conn

        class _Tx:
            def __enter__(self):
                conn.execute("BEGIN IMMEDIATE")

            def __exit__(self, exc_type, *_):
                conn.execute("ROLLBACK" if exc_type else "COMMIT")

        return _Tx()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class Ledger:
    """Answers per person and team; tokens and time per Mac."""

    def __init__(self, db: Database, *, clock=time.time):
        self.db = db
        self._clock = clock

    # -- writes ----------------------------------------------------------------

    def record_answer(self, *, id: str, person: str | None, team: str, model: str,
                      prompt_tokens: int, completion_tokens: int, charged: int, status: str,
                      failovers: int, served_by: list[str], seconds: float | None = None,
                      wait_s: float | None = None, t: float | None = None) -> None:
        t = self._clock() if t is None else t
        day = day_key(t)
        statements = [(
            "INSERT OR IGNORE INTO answers (id, t, person, team, model, prompt_tokens, "
            "completion_tokens, charged, status, failovers, served_by, seconds, wait_s) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (id, t, person, team, model, prompt_tokens, completion_tokens, charged, status,
             failovers, json.dumps(sorted(served_by)), seconds, wait_s))]
        # Every Mac in the pipeline helped produce every completion token.
        for node in served_by:
            statements.append((
                "INSERT INTO node_days (node, day, tokens) VALUES (?,?,?) "
                "ON CONFLICT (node, day) DO UPDATE SET tokens = tokens + excluded.tokens",
                (node, day, completion_tokens)))
        self.db.write_many(statements)

    def track_nodes(self, nodes: list[dict], elapsed_s: float) -> None:
        """Add `elapsed_s` of online and lending time; remember label and last seen.

        Each dict: id, label, host, online (bool), lending (bool).
        """
        now = self._clock()
        day = day_key(now)
        statements = []
        for n in nodes:
            if not n["online"]:
                continue
            statements.append((
                "INSERT INTO nodes VALUES (?,?,?,?,?) ON CONFLICT (id) DO UPDATE SET "
                "label = excluded.label, host = excluded.host, last_seen = excluded.last_seen",
                (n["id"], n["label"], n["host"], now, now)))
            statements.append((
                "INSERT INTO node_days (node, day, online_s, lending_s) VALUES (?,?,?,?) "
                "ON CONFLICT (node, day) DO UPDATE SET online_s = online_s + excluded.online_s,"
                " lending_s = lending_s + excluded.lending_s",
                (n["id"], day, elapsed_s, elapsed_s if n["lending"] else 0.0)))
        if statements:
            self.db.write_many(statements)

    # -- reads -----------------------------------------------------------------

    def spent_today(self, *, team: str | None = None, person: str | None = None) -> int:
        column, value = ("team", team) if team is not None else ("person", person)
        row = self.db.query(f"SELECT COALESCE(SUM(charged), 0) FROM answers "
                            f"WHERE {column} = ? AND t >= ?",
                            (value, day_start(self._clock())))
        return int(row[0][0])

    def since(self, days: int) -> float:
        """Local midnight `days - 1` days ago: days=1 is today."""
        start = dt.datetime.fromtimestamp(day_start(self._clock())) - dt.timedelta(days=days - 1)
        return start.timestamp()

    def usage(self, by: str, days: int) -> list[dict]:
        """Totals per person or per team since `days` local days ago."""
        if by not in ("person", "team"):
            raise ValueError("by debe ser person o team")
        rows = self.db.query(
            f"SELECT {by} AS who, team, COUNT(*) AS requests, "
            "SUM(charged) AS tokens, SUM(prompt_tokens) AS prompt_tokens, "
            "SUM(completion_tokens) AS completion_tokens, "
            "SUM(status = 'failed') AS failures, SUM(failovers) AS failovers, MAX(t) AS last, "
            # Speed of finished answers only: tokens over the time spent generating them.
            "SUM(CASE WHEN status = 'done' AND seconds > 0 THEN completion_tokens END) "
            "AS timed_tokens, SUM(CASE WHEN status = 'done' AND seconds > 0 THEN seconds END) "
            "AS timed_s, AVG(wait_s) AS wait_s, MAX(wait_s) AS max_wait_s "
            f"FROM answers WHERE t >= ? GROUP BY {by}"
            + (", team" if by == "person" else ""),
            (self.since(days),))
        return [dict(r) for r in rows]

    def contribution(self, days: int) -> dict[str, dict]:
        """Per Mac: tokens it helped produce, seconds online and lending."""
        first = day_key(self.since(days))
        rows = self.db.query(
            "SELECT node, SUM(tokens) AS tokens, SUM(online_s) AS online_s, "
            "SUM(lending_s) AS lending_s FROM node_days WHERE day >= ? GROUP BY node", (first,))
        return {r["node"]: dict(tokens=r["tokens"], online_s=r["online_s"],
                                lending_s=r["lending_s"]) for r in rows}

    def known_nodes(self) -> list[dict]:
        return [dict(r) for r in self.db.query("SELECT * FROM nodes")]

    def recent(self, n: int = 30) -> list[dict]:
        rows = self.db.query("SELECT * FROM answers ORDER BY t DESC LIMIT ?", (n,))
        return [dict(r, served_by=json.loads(r["served_by"])) for r in rows]
