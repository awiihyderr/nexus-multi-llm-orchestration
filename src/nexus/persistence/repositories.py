"""Tenant-scoped repositories over the SQLite store.

Each repository exposes a narrow, intention-revealing API. Notably
:class:`UsageLedger` is the authority for *all* cost questions in the system --
the budget guard, the per-tenant quota endpoint and the eval harness all read
the same aggregates, so no two components can disagree about what was spent.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from nexus.errors import ApprovalNotFoundError, TenantNotFoundError
from nexus.persistence.db import Database, dumps, loads
from nexus.schemas.approvals import ApprovalRecord, ApprovalStatus, ProposedAction
from nexus.schemas.llm import TokenUsage
from nexus.schemas.tenancy import Principal, TenantRecord


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_api_key(raw_key: str) -> str:
    """Store only a digest of API keys, never the key itself."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class TenantRepository:
    """CRUD for tenant records."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert(self, tenant: TenantRecord) -> None:
        self.db.execute(
            """
            INSERT INTO tenants (tenant_id, name, budget_usd, rpm_quota,
                                 allowed_groups, data_residency, active)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id) DO UPDATE SET
                name=excluded.name,
                budget_usd=excluded.budget_usd,
                rpm_quota=excluded.rpm_quota,
                allowed_groups=excluded.allowed_groups,
                data_residency=excluded.data_residency,
                active=excluded.active
            """,
            (
                tenant.tenant_id,
                tenant.name,
                tenant.budget_usd,
                tenant.rpm_quota,
                dumps(tenant.allowed_groups),
                tenant.data_residency,
                int(tenant.active),
            ),
        )

    def get(self, tenant_id: str) -> TenantRecord:
        row = self.db.query_one("SELECT * FROM tenants WHERE tenant_id = ?", (tenant_id,))
        if row is None:
            raise TenantNotFoundError(f"Unknown tenant '{tenant_id}'", tenant_id=tenant_id)
        return self._to_model(row)

    def find(self, tenant_id: str) -> TenantRecord | None:
        row = self.db.query_one("SELECT * FROM tenants WHERE tenant_id = ?", (tenant_id,))
        return self._to_model(row) if row else None

    def list_all(self) -> list[TenantRecord]:
        rows = self.db.query_all("SELECT * FROM tenants ORDER BY tenant_id")
        return [self._to_model(r) for r in rows]

    @staticmethod
    def _to_model(row: Any) -> TenantRecord:
        return TenantRecord(
            tenant_id=row["tenant_id"],
            name=row["name"],
            budget_usd=row["budget_usd"],
            rpm_quota=row["rpm_quota"],
            allowed_groups=loads(row["allowed_groups"], []),
            data_residency=row["data_residency"],
            active=bool(row["active"]),
        )


class ApiKeyRepository:
    """API-key -> :class:`Principal` resolution for local testing auth."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def register(
        self,
        *,
        raw_key: str,
        principal_id: str,
        tenant_id: str,
        display_name: str,
        role: str,
        groups: list[str],
        scopes: list[str],
    ) -> None:
        self.db.execute(
            """
            INSERT INTO api_keys (key_hash, principal_id, tenant_id, display_name,
                                  role, groups, scopes, active)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(key_hash) DO UPDATE SET
                principal_id=excluded.principal_id,
                tenant_id=excluded.tenant_id,
                display_name=excluded.display_name,
                role=excluded.role,
                groups=excluded.groups,
                scopes=excluded.scopes,
                active=1
            """,
            (
                hash_api_key(raw_key),
                principal_id,
                tenant_id,
                display_name,
                role,
                dumps(groups),
                dumps(scopes),
            ),
        )

    def resolve(self, raw_key: str) -> Principal | None:
        row = self.db.query_one(
            "SELECT * FROM api_keys WHERE key_hash = ? AND active = 1",
            (hash_api_key(raw_key),),
        )
        if row is None:
            return None
        return Principal(
            principal_id=row["principal_id"],
            tenant_id=row["tenant_id"],
            display_name=row["display_name"],
            role=row["role"],
            groups=loads(row["groups"], []),
            scopes=loads(row["scopes"], []),
        )


class UsageLedger:
    """Append-only token/cost ledger -- the single source of truth for spend."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def record(
        self,
        *,
        tenant_id: str,
        model_id: str,
        usage: TokenUsage,
        source: str,
        latency_ms: float,
        purpose: str = "generic",
        pattern: str = "independent",
        principal_id: str | None = None,
        run_id: str | None = None,
        trace_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Append one call's usage. Called after every gateway invocation."""
        self.db.execute(
            """
            INSERT INTO usage_ledger (ts, tenant_id, principal_id, run_id, trace_id,
                                      request_id, purpose, model_id, pattern, source,
                                      prompt_tokens, completion_tokens, total_tokens,
                                      cost_usd, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                tenant_id,
                principal_id,
                run_id,
                trace_id,
                request_id,
                purpose,
                model_id,
                pattern,
                source,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                usage.estimated_cost_usd,
                latency_ms,
            ),
        )

    def tenant_spend_usd(self, tenant_id: str) -> float:
        """Billable spend for one tenant (cache/mock rows are $0 by construction)."""
        return float(
            self.db.scalar(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM usage_ledger WHERE tenant_id = ?",
                (tenant_id,),
                default=0.0,
            )
        )

    def global_spend_usd(self) -> float:
        """Cumulative spend across all tenants -- enforces the global hard cap."""
        return float(
            self.db.scalar(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM usage_ledger", default=0.0
            )
        )

    def live_spend_usd(self) -> float:
        """Spend attributable to real upstream calls only."""
        return float(
            self.db.scalar(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM usage_ledger WHERE source = 'live'",
                default=0.0,
            )
        )

    def recent_request_count(self, tenant_id: str, window_seconds: int = 60) -> int:
        """Rows in the trailing window -- backs the per-tenant RPM quota."""
        rows = self.db.query_all(
            "SELECT ts FROM usage_ledger WHERE tenant_id = ? ORDER BY id DESC LIMIT 500",
            (tenant_id,),
        )
        now = datetime.now(timezone.utc)
        count = 0
        for row in rows:
            try:
                ts = datetime.fromisoformat(row["ts"])
            except ValueError:
                continue
            if (now - ts).total_seconds() <= window_seconds:
                count += 1
        return count

    def summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Aggregate report used by ``/v1/admin/usage`` and the eval harness."""
        where, params = ("WHERE tenant_id = ?", (tenant_id,)) if tenant_id else ("", ())
        row = self.db.query_one(
            f"""
            SELECT COUNT(*)                        AS calls,
                   COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                   COALESCE(SUM(total_tokens), 0)  AS total_tokens,
                   COALESCE(SUM(cost_usd), 0)      AS cost_usd,
                   COALESCE(AVG(latency_ms), 0)    AS avg_latency_ms
            FROM usage_ledger {where}
            """,
            params,
        )
        by_source = {
            r["source"]: {"calls": r["calls"], "cost_usd": round(r["cost_usd"], 8)}
            for r in self.db.query_all(
                f"SELECT source, COUNT(*) AS calls, COALESCE(SUM(cost_usd),0) AS cost_usd "
                f"FROM usage_ledger {where} GROUP BY source",
                params,
            )
        }
        by_model = {
            r["model_id"]: {
                "calls": r["calls"],
                "total_tokens": r["total_tokens"],
                "cost_usd": round(r["cost_usd"], 8),
            }
            for r in self.db.query_all(
                f"SELECT model_id, COUNT(*) AS calls, COALESCE(SUM(total_tokens),0) AS total_tokens,"
                f" COALESCE(SUM(cost_usd),0) AS cost_usd FROM usage_ledger {where} "
                f"GROUP BY model_id ORDER BY cost_usd DESC",
                params,
            )
        }
        assert row is not None  # COUNT(*) always returns a row
        return {
            "tenant_id": tenant_id or "*",
            "calls": row["calls"],
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
            "total_tokens": row["total_tokens"],
            "cost_usd": round(row["cost_usd"], 8),
            "avg_latency_ms": round(row["avg_latency_ms"], 2),
            "by_source": by_source,
            "by_model": by_model,
        }


class ApprovalRepository:
    """Persistence + lifecycle transitions for HITL approval records."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(
        self,
        *,
        tenant_id: str,
        thread_id: str,
        action: ProposedAction,
        workflow: str = "enterprise_agent",
        requested_by: str = "agent:planner",
        trace_id: str | None = None,
    ) -> ApprovalRecord:
        record = ApprovalRecord(
            approval_id=f"apr_{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            thread_id=thread_id,
            workflow=workflow,
            status=ApprovalStatus.PENDING,
            action=action,
            requested_by=requested_by,
            trace_id=trace_id,
        )
        self.db.execute(
            """
            INSERT INTO approvals (approval_id, tenant_id, thread_id, workflow, status,
                                   action, requested_by, requested_at, trace_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.approval_id,
                record.tenant_id,
                record.thread_id,
                record.workflow,
                record.status.value,
                dumps(record.action.model_dump(mode="json")),
                record.requested_by,
                record.requested_at.isoformat(),
                record.trace_id,
            ),
        )
        return record

    def get(self, approval_id: str, tenant_id: str | None = None) -> ApprovalRecord:
        """Fetch one approval. ``tenant_id`` enforces cross-tenant isolation."""
        if tenant_id:
            row = self.db.query_one(
                "SELECT * FROM approvals WHERE approval_id = ? AND tenant_id = ?",
                (approval_id, tenant_id),
            )
        else:
            row = self.db.query_one(
                "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)
            )
        if row is None:
            raise ApprovalNotFoundError(
                f"No approval '{approval_id}' visible to this tenant",
                approval_id=approval_id,
                tenant_id=tenant_id,
            )
        return self._to_model(row)

    def list_pending(self, tenant_id: str) -> list[ApprovalRecord]:
        rows = self.db.query_all(
            "SELECT * FROM approvals WHERE tenant_id = ? AND status = 'pending' "
            "ORDER BY requested_at DESC",
            (tenant_id,),
        )
        return [self._to_model(r) for r in rows]

    def list_for_thread(self, thread_id: str, tenant_id: str) -> list[ApprovalRecord]:
        rows = self.db.query_all(
            "SELECT * FROM approvals WHERE thread_id = ? AND tenant_id = ? "
            "ORDER BY requested_at DESC",
            (thread_id, tenant_id),
        )
        return [self._to_model(r) for r in rows]

    def decide(
        self,
        *,
        approval_id: str,
        tenant_id: str,
        status: ApprovalStatus,
        decided_by: str,
        reason: str = "",
        edited_payload: dict[str, Any] | None = None,
    ) -> ApprovalRecord:
        self.db.execute(
            """
            UPDATE approvals
               SET status = ?, decided_by = ?, decided_at = ?,
                   decision_reason = ?, edited_payload = ?
             WHERE approval_id = ? AND tenant_id = ?
            """,
            (
                status.value,
                decided_by,
                _now(),
                reason,
                dumps(edited_payload) if edited_payload is not None else None,
                approval_id,
                tenant_id,
            ),
        )
        return self.get(approval_id, tenant_id)

    @staticmethod
    def _to_model(row: Any) -> ApprovalRecord:
        return ApprovalRecord(
            approval_id=row["approval_id"],
            tenant_id=row["tenant_id"],
            thread_id=row["thread_id"],
            workflow=row["workflow"],
            status=ApprovalStatus(row["status"]),
            action=ProposedAction.model_validate(loads(row["action"], {})),
            requested_by=row["requested_by"],
            requested_at=datetime.fromisoformat(row["requested_at"]),
            decided_by=row["decided_by"],
            decided_at=(
                datetime.fromisoformat(row["decided_at"]) if row["decided_at"] else None
            ),
            decision_reason=row["decision_reason"],
            edited_payload=loads(row["edited_payload"], None),
            trace_id=row["trace_id"],
        )


class RunRepository:
    """Agent run history, keyed by ``run_id`` and grouped by LangGraph thread."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(
        self, *, run_id: str, tenant_id: str, thread_id: str, query: str, trace_id: str
    ) -> None:
        now = _now()
        self.db.execute(
            """
            INSERT INTO runs (run_id, tenant_id, thread_id, status, query,
                              response, trace_id, created_at, updated_at)
            VALUES (?, ?, ?, 'running', ?, NULL, ?, ?, ?)
            """,
            (run_id, tenant_id, thread_id, query, trace_id, now, now),
        )

    def finish(self, *, run_id: str, status: str, response: dict[str, Any]) -> None:
        self.db.execute(
            "UPDATE runs SET status = ?, response = ?, updated_at = ? WHERE run_id = ?",
            (status, dumps(response), _now(), run_id),
        )

    def get(self, run_id: str, tenant_id: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT * FROM runs WHERE run_id = ? AND tenant_id = ?", (run_id, tenant_id)
        )
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "tenant_id": row["tenant_id"],
            "thread_id": row["thread_id"],
            "status": row["status"],
            "query": row["query"],
            "response": loads(row["response"], None),
            "trace_id": row["trace_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_for_tenant(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT run_id, thread_id, status, query, created_at, updated_at "
            "FROM runs WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
            (tenant_id, limit),
        )
        return [dict(r) for r in rows]


class EventRepository:
    """Outbound domain events -- the webhook delivery queue."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def emit(self, *, tenant_id: str, event_type: str, payload: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT INTO events (ts, tenant_id, event_type, payload, delivered) "
            "VALUES (?, ?, ?, ?, 0)",
            (_now(), tenant_id, event_type, dumps(payload)),
        )

    def list_for_tenant(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM events WHERE tenant_id = ? ORDER BY id DESC LIMIT ?",
            (tenant_id, limit),
        )
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "event_type": r["event_type"],
                "payload": loads(r["payload"], {}),
                "delivered": bool(r["delivered"]),
            }
            for r in rows
        ]

    def mark_delivered(self, event_id: int) -> None:
        self.db.execute("UPDATE events SET delivered = 1 WHERE id = ?", (event_id,))


class JobRepository:
    """Async/scheduled workflow executions."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create(self, *, tenant_id: str, kind: str, payload: dict[str, Any]) -> str:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        self.db.execute(
            "INSERT INTO jobs (job_id, tenant_id, kind, status, payload, created_at) "
            "VALUES (?, ?, ?, 'queued', ?, ?)",
            (job_id, tenant_id, kind, dumps(payload), _now()),
        )
        return job_id

    def mark_running(self, job_id: str) -> None:
        self.db.execute(
            "UPDATE jobs SET status = 'running', started_at = ? WHERE job_id = ?",
            (_now(), job_id),
        )

    def mark_done(self, job_id: str, result: dict[str, Any]) -> None:
        self.db.execute(
            "UPDATE jobs SET status = 'succeeded', result = ?, finished_at = ? WHERE job_id = ?",
            (dumps(result), _now(), job_id),
        )

    def mark_failed(self, job_id: str, error: str) -> None:
        self.db.execute(
            "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE job_id = ?",
            (error[:2000], _now(), job_id),
        )

    def get(self, job_id: str, tenant_id: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT * FROM jobs WHERE job_id = ? AND tenant_id = ?", (job_id, tenant_id)
        )
        if row is None:
            return None
        return {
            "job_id": row["job_id"],
            "tenant_id": row["tenant_id"],
            "kind": row["kind"],
            "status": row["status"],
            "payload": loads(row["payload"], {}),
            "result": loads(row["result"], None),
            "error": row["error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }

    def list_for_tenant(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT job_id, kind, status, created_at, finished_at FROM jobs "
            "WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
            (tenant_id, limit),
        )
        return [dict(r) for r in rows]
