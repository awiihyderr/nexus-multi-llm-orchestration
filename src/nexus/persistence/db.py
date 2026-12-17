"""SQLite connection management and schema migration.

Why raw ``sqlite3`` instead of an ORM: the data model here is small, the queries
are analytical (SUM over the usage ledger for budget guards), and keeping SQL
explicit makes the PostgreSQL migration path obvious. The DDL below is
intentionally portable -- JSON columns are stored as TEXT, and the only
SQLite-specific pragmas live in :meth:`Database._configure`.

To move to PostgreSQL: swap the connection in :class:`Database` for a psycopg
pool and change ``?`` placeholders to ``%s``; the repositories above it are
otherwise unchanged.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Tenants -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id      TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    budget_usd     REAL NOT NULL,
    rpm_quota      INTEGER NOT NULL DEFAULT 60,
    allowed_groups TEXT NOT NULL DEFAULT '[]',
    data_residency TEXT NOT NULL DEFAULT 'us',
    active         INTEGER NOT NULL DEFAULT 1
);

-- API keys (local testing auth) ---------------------------------------------
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash     TEXT PRIMARY KEY,
    principal_id TEXT NOT NULL,
    tenant_id    TEXT NOT NULL REFERENCES tenants(tenant_id),
    display_name TEXT NOT NULL,
    role         TEXT NOT NULL,
    groups       TEXT NOT NULL DEFAULT '[]',
    scopes       TEXT NOT NULL DEFAULT '[]',
    active       INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id);

-- Usage / cost ledger -------------------------------------------------------
CREATE TABLE IF NOT EXISTS usage_ledger (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                TEXT NOT NULL,
    tenant_id         TEXT NOT NULL,
    principal_id      TEXT,
    run_id            TEXT,
    trace_id          TEXT,
    request_id        TEXT,
    purpose           TEXT NOT NULL DEFAULT 'generic',
    model_id          TEXT NOT NULL,
    pattern           TEXT NOT NULL DEFAULT 'independent',
    source            TEXT NOT NULL DEFAULT 'mock',
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    cost_usd          REAL NOT NULL DEFAULT 0.0,
    latency_ms        REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_ledger_tenant ON usage_ledger(tenant_id);
CREATE INDEX IF NOT EXISTS idx_ledger_source ON usage_ledger(source);
CREATE INDEX IF NOT EXISTS idx_ledger_run ON usage_ledger(run_id);

-- HITL approvals ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS approvals (
    approval_id     TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    thread_id       TEXT NOT NULL,
    workflow        TEXT NOT NULL DEFAULT 'enterprise_agent',
    status          TEXT NOT NULL DEFAULT 'pending',
    action          TEXT NOT NULL,
    requested_by    TEXT NOT NULL DEFAULT 'agent:planner',
    requested_at    TEXT NOT NULL,
    decided_by      TEXT,
    decided_at      TEXT,
    decision_reason TEXT,
    edited_payload  TEXT,
    trace_id        TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_tenant_status ON approvals(tenant_id, status);
CREATE INDEX IF NOT EXISTS idx_approvals_thread ON approvals(thread_id);

-- Agent runs ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    tenant_id  TEXT NOT NULL,
    thread_id  TEXT NOT NULL,
    status     TEXT NOT NULL,
    query      TEXT NOT NULL,
    response   TEXT,
    trace_id   TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_tenant ON runs(tenant_id);
CREATE INDEX IF NOT EXISTS idx_runs_thread ON runs(thread_id);

-- Outbound event hooks (webhook simulation) ---------------------------------
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    tenant_id  TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload    TEXT NOT NULL,
    delivered  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_tenant ON events(tenant_id);

-- Async jobs (scheduled / background workflow execution) --------------------
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,
    payload     TEXT NOT NULL,
    result      TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_tenant_status ON jobs(tenant_id, status);
"""

_MUTABLE_TABLES = ("usage_ledger", "approvals", "runs", "events", "jobs")
_ALL_TABLES = (*_MUTABLE_TABLES, "api_keys", "tenants")


class Database:
    """Thread-safe SQLite wrapper with a migrated schema.

    A single connection guarded by a re-entrant lock is the right trade-off for
    a local, single-process deployment: it avoids lock contention errors from
    concurrent LangGraph nodes while keeping WAL-mode read performance.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self.migrate()

    def _configure(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")

    def migrate(self) -> None:
        """Apply the schema (idempotent) and stamp the schema version."""
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES('version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )
            self._conn.commit()

    @contextmanager
    def cursor(self) -> Iterator[sqlite3.Cursor]:
        """Transactional cursor: commits on success, rolls back on error."""
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.cursor() as cur:
            cur.execute(sql, params)

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()

    def scalar(self, sql: str, params: tuple[Any, ...] = (), default: Any = 0) -> Any:
        row = self.query_one(sql, params)
        if row is None or row[0] is None:
            return default
        return row[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Test / demo helpers ------------------------------------------------
    def truncate_all(self) -> None:
        """Wipe transactional data, preserving tenants and API keys."""
        with self.cursor() as cur:
            for table in _MUTABLE_TABLES:
                cur.execute(f"DELETE FROM {table}")

    def wipe(self) -> None:
        """Wipe every table including tenancy (test fixture support)."""
        with self.cursor() as cur:
            for table in _ALL_TABLES:
                cur.execute(f"DELETE FROM {table}")


def dumps(value: Any) -> str:
    """JSON-encode a value for a TEXT column (stable key order for diffability)."""
    return json.dumps(value, sort_keys=True, default=str)


def loads(value: str | None, default: Any = None) -> Any:
    """Decode a JSON TEXT column, tolerating NULL and malformed rows."""
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


_DB: Database | None = None
_DB_LOCK = threading.Lock()


def get_database(path: str | Path | None = None) -> Database:
    """Process-wide database singleton."""
    global _DB
    with _DB_LOCK:
        if _DB is None:
            if path is None:
                from nexus.config import get_settings

                settings = get_settings()
                path = settings.resolve_path(settings.nexus_db_path)
            _DB = Database(path)
        return _DB


def reset_database(path: str | Path | None = None) -> Database:
    """Drop the singleton and rebuild it (test fixture support)."""
    global _DB
    with _DB_LOCK:
        if _DB is not None:
            _DB.close()
            _DB = None
    return get_database(path)
