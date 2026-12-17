"""FastAPI dependency wiring.

Expensive objects -- the compiled LangGraph workflow, the ingested corpus, the
model gateway -- are built once per process and shared. Per-request objects are
only the cheap ones: the authenticated principal and the trace context.

Authentication is API-key based via the ``X-API-Key`` header, which is
appropriate for a local build. The production path (OIDC bearer tokens, JWT
claims mapped onto :class:`~nexus.schemas.tenancy.Principal`) swaps
:func:`require_principal` and nothing else -- every authorisation decision
downstream already reads the ``Principal``, never the raw header.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, Request

from nexus.agents.nodes.deps import AgentDeps
from nexus.agents.runtime import AgentRuntime
from nexus.config import Settings, get_settings
from nexus.connectors.m365_graph_mock import M365GraphMockConnector
from nexus.connectors.sharepoint_mock import SharePointMockConnector
from nexus.errors import AuthenticationError
from nexus.mcp_layer.client import ToolClient
from nexus.observability import get_logger
from nexus.persistence.db import Database, get_database
from nexus.rag.retriever import HybridRetriever
from nexus.schemas.tenancy import Principal
from nexus.tenancy.service import TenancyService

log = get_logger(__name__)

API_KEY_HEADER = "X-API-Key"


@lru_cache(maxsize=1)
def bootstrap() -> AgentDeps:
    """Build the process-wide dependency graph exactly once.

    Also seeds demo tenancy so a freshly cloned repo serves requests
    immediately after ``uvicorn`` starts.
    """
    from nexus.tenancy.seed import seed_tenancy

    settings = get_settings()
    db = get_database()
    seed_tenancy(db)

    retriever = HybridRetriever(settings=settings)
    retriever.ingest_directory(settings.resolve_path("data/sample_docs"))

    sharepoint = SharePointMockConnector()
    services = {
        "retriever": retriever,
        "connector": sharepoint,
        "graph": M365GraphMockConnector(sharepoint),
    }
    deps = AgentDeps.build(settings=settings, db=db, retriever=retriever)
    deps.services.update(services)
    deps.tools = ToolClient(services=deps.services)
    log.info(
        "api.bootstrap",
        mode="mock" if settings.mock_llm else "live",
        documents=len(retriever.documents),
        tools=len(deps.tools.tool_names()),
    )
    return deps


@lru_cache(maxsize=1)
def get_runtime() -> AgentRuntime:
    """Process-wide agent runtime (compiles the graph on first use)."""
    from nexus.agents.graph import CompiledWorkflow

    return AgentRuntime(workflow=CompiledWorkflow(bootstrap()))


def reset_dependencies() -> None:
    """Clear cached singletons (test fixture support)."""
    bootstrap.cache_clear()
    get_runtime.cache_clear()


# --- Request-scoped dependencies -------------------------------------------


def get_db() -> Database:
    return bootstrap().db


def get_app_settings() -> Settings:
    return bootstrap().settings


def get_retriever() -> HybridRetriever:
    return bootstrap().retriever


def get_tool_client() -> ToolClient:
    return bootstrap().tools


def get_tenancy() -> TenancyService:
    return TenancyService(bootstrap().db)


def require_principal(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None,
) -> Principal:
    """Authenticate the caller and attach the principal to request state."""
    if not x_api_key:
        raise AuthenticationError(
            f"Missing {API_KEY_HEADER} header. Use one of the demo keys from "
            f"GET /v1/admin/demo-keys."
        )
    principal = get_tenancy().authenticate(x_api_key)
    request.state.principal = principal
    # Stash the raw key so a route can opt into the real MCP stdio transport,
    # where the server subprocess must authenticate the session itself.
    request.state.api_key = x_api_key

    trace = getattr(request.state, "trace", None)
    if trace is not None:
        trace.tenant_id = principal.tenant_id
        trace.user_id = principal.principal_id
    return principal


def require_scope(scope: str):
    """Build a dependency asserting the caller holds ``scope``."""

    def dependency(
        principal: Annotated[Principal, Depends(require_principal)],
    ) -> Principal:
        TenancyService.require_scope(principal, scope)
        return principal

    return dependency


def enforce_quota(
    principal: Annotated[Principal, Depends(require_principal)],
) -> Principal:
    """Reject the request if the tenant is over its per-minute quota."""
    get_tenancy().enforce_rate_quota(principal)
    return principal


CurrentPrincipal = Annotated[Principal, Depends(require_principal)]
RuntimeDep = Annotated[AgentRuntime, Depends(get_runtime)]
RetrieverDep = Annotated[HybridRetriever, Depends(get_retriever)]
ToolClientDep = Annotated[ToolClient, Depends(get_tool_client)]
TenancyDep = Annotated[TenancyService, Depends(get_tenancy)]
DatabaseDep = Annotated[Database, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
