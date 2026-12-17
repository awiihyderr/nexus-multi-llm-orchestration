"""Admin and observability endpoints: usage, budget, quotas, metrics, events.

These are what make the cost-control story checkable rather than asserted. The
usage endpoint reads the same ledger aggregates the budget guard enforces
against, so what you see here is exactly what the guard sees.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from nexus.api.deps import (
    CurrentPrincipal,
    DatabaseDep,
    SettingsDep,
    TenancyDep,
    bootstrap,
    require_scope,
)
from nexus.observability.metrics import METRICS
from nexus.persistence.repositories import EventRepository, TenantRepository, UsageLedger
from nexus.schemas.tenancy import Principal
from nexus.tenancy.seed import DEMO_API_KEYS

router = APIRouter(prefix="/v1/admin", tags=["admin"])

AdminScope = Annotated[Principal, Depends(require_scope("*"))]


@router.get("/usage", summary="Token and cost usage for the caller's tenant")
def usage(principal: CurrentPrincipal, db: DatabaseDep) -> dict[str, Any]:
    """Per-tenant usage rollup: calls, tokens, cost, split by source and model."""
    return UsageLedger(db).summary(principal.tenant_id)


@router.get("/usage/global", summary="Installation-wide usage (admin only)")
def global_usage(_principal: AdminScope, db: DatabaseDep) -> dict[str, Any]:
    """Cross-tenant usage rollup -- requires an admin key."""
    ledger = UsageLedger(db)
    tenants = TenantRepository(db).list_all()
    return {
        "all_tenants": ledger.summary(None),
        "live_spend_usd": round(ledger.live_spend_usd(), 8),
        "by_tenant": {
            tenant.tenant_id: ledger.summary(tenant.tenant_id) for tenant in tenants
        },
    }


@router.get("/budget", summary="Budget guard state")
def budget(principal: CurrentPrincipal, settings: SettingsDep) -> dict[str, Any]:
    """Global and per-tenant spend ceilings with current headroom."""
    deps = bootstrap()
    guard = deps.gateway.budget
    return {
        "mode": "mock" if settings.mock_llm else "live",
        "global": guard.snapshot(),
        "tenant": {
            "tenant_id": principal.tenant_id,
            "budget_usd": guard.tenant_budget(principal.tenant_id),
            "spent_usd": round(guard.ledger.tenant_spend_usd(principal.tenant_id), 8),
            "effective_request_ceiling_usd": round(
                guard.request_ceiling(principal.tenant_id), 8
            ),
        },
        "limits": {
            "max_cost_per_request_usd": settings.max_cost_per_request_usd,
            "max_output_tokens_hard_cap": settings.max_output_tokens_hard_cap,
            "default_max_output_tokens": settings.default_max_output_tokens,
        },
        "cache": deps.gateway.cache.stats(),
    }


@router.get("/quota", summary="Tenant quota snapshot")
def quota(principal: CurrentPrincipal, tenancy: TenancyDep) -> dict[str, Any]:
    """Budget utilisation and requests-per-minute consumption."""
    return tenancy.quota_snapshot(principal.tenant_id)


@router.get("/tenants", summary="List tenants (admin only)")
def tenants(_principal: AdminScope, tenancy: TenancyDep) -> dict[str, Any]:
    records = tenancy.tenants.list_all()
    return {
        "count": len(records),
        "tenants": [
            {
                **record.model_dump(mode="json"),
                **tenancy.quota_snapshot(record.tenant_id),
            }
            for record in records
        ],
    }


@router.get("/metrics", summary="In-process metrics snapshot")
def metrics() -> dict[str, Any]:
    """Counters and latency histograms (Prometheus-shaped, JSON-encoded)."""
    return METRICS.snapshot()


@router.get("/gateway", summary="Model gateway status")
def gateway_status() -> dict[str, Any]:
    """Execution mode, cache stats, budget headroom and circuit-breaker state."""
    return bootstrap().gateway.status()


@router.get("/events", summary="Emitted domain events")
def events(
    principal: CurrentPrincipal,
    db: DatabaseDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> dict[str, Any]:
    """Outbound event log (``run.*``, ``approval.*``, ``action.*``).

    This is the webhook delivery queue: in a hosted deployment a dispatcher
    drains it and POSTs to tenant-registered endpoints.
    """
    records = EventRepository(db).list_for_tenant(principal.tenant_id, limit=limit)
    return {"count": len(records), "events": records}


@router.get("/demo-keys", summary="Demo API keys for local testing")
def demo_keys() -> dict[str, Any]:
    """The seeded demo principals.

    Exposed because this is a *local* build whose whole point is to be driven by
    hand; it is the first thing a reviewer needs. It would not exist in a hosted
    deployment, where keys are issued per tenant and never enumerable.
    """
    return {
        "note": (
            "Local demo keys only. Pass one as the X-API-Key header. "
            "They exist because this build is meant to be explored by hand."
        ),
        "keys": [
            {
                "api_key": key,
                "tenant_id": attrs["tenant_id"],
                "display_name": attrs["display_name"],
                "role": attrs["role"],
                "groups": attrs["groups"],
                "scopes": attrs["scopes"],
            }
            for key, attrs in DEMO_API_KEYS.items()
        ],
    }
