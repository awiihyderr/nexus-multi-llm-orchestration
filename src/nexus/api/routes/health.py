"""Liveness, readiness and model-catalog endpoints (unauthenticated)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response, status

from nexus import __version__
from nexus.api.deps import bootstrap
from nexus.gateway import catalog

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
def health() -> dict[str, Any]:
    """Process is up. Deliberately does no I/O so it cannot fail slowly."""
    return {"status": "ok", "service": "nexus", "version": __version__}


@router.get("/health/ready", summary="Readiness probe")
def ready(response: Response) -> dict[str, Any]:
    """Every dependency is initialised and the system can serve a real request.

    Each subsystem is checked independently so a failure names the culprit; the
    endpoint returns 503 if any check fails, which is what a load balancer or
    orchestrator needs in order to hold traffic back.
    """
    checks: dict[str, Any] = {}
    healthy = True

    deps = bootstrap()

    # Database
    try:
        deps.db.scalar("SELECT 1")
        checks["database"] = {"ok": True, "path": str(deps.db.path)}
    except Exception as exc:
        healthy = False
        checks["database"] = {"ok": False, "error": str(exc)[:200]}

    # Retrieval index
    chunk_count = deps.retriever.vector_store.count()
    checks["retrieval"] = {
        "ok": chunk_count > 0,
        "documents": len(deps.retriever.documents),
        "chunks": chunk_count,
        "lexical_chunks": deps.retriever.lexical_index.count(),
    }
    healthy = healthy and chunk_count > 0

    # Tool plane
    tool_names = deps.tools.tool_names()
    checks["mcp_tools"] = {"ok": bool(tool_names), "count": len(tool_names), "tools": tool_names}
    healthy = healthy and bool(tool_names)

    # Model gateway + budget headroom
    gateway_status = deps.gateway.status()
    budget = gateway_status["budget"]
    has_headroom = budget["global_remaining_usd"] > 0 or deps.settings.mock_llm
    checks["gateway"] = {
        "ok": has_headroom,
        "mode": gateway_status["mode"],
        "catalog_size": gateway_status["catalog_size"],
        "budget": budget,
        "cache_entries": gateway_status["cache"]["entries"],
    }
    healthy = healthy and has_headroom

    # Connectors
    connector = deps.services.get("connector")
    if connector is not None:
        connector_health = connector.health()
        checks["connectors"] = {
            "ok": connector_health["status"] == "ready",
            **{k: connector_health[k] for k in ("source_system", "documents", "mode")},
        }
        healthy = healthy and connector_health["status"] == "ready"

    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready" if healthy else "degraded",
        "version": __version__,
        "checks": checks,
    }


@router.get("/v1/models", tags=["gateway"], summary="Routable model catalog")
def models() -> dict[str, Any]:
    """The model catalog with price cards, capabilities and latency classes."""
    entries = catalog.catalog_summary()
    return {
        "count": len(entries),
        "free_count": sum(1 for e in entries if e["is_free"]),
        "models": entries,
    }
