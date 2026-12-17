"""Dependency container shared by every graph node.

LangGraph nodes are plain callables, which makes dependency injection a design
decision rather than something a framework does for you. The approach here:
nodes are *methods closed over* an :class:`AgentDeps` instance, so

* no node reaches for a global singleton (every collaborator is explicit and
  substitutable in tests);
* no live object is ever written into graph state, which is what keeps a thread
  resumable in another process after a human approval.

The principal is *reconstructed from state* on each node entry rather than held
here, because a single compiled graph serves every tenant and every caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from nexus.agents.state import AgentState
from nexus.config import Settings, get_settings
from nexus.gateway.orchestrator import MultiModelOrchestrator
from nexus.gateway.service import ModelGateway
from nexus.mcp_layer.client import ToolClient
from nexus.persistence.db import Database, get_database
from nexus.persistence.repositories import ApprovalRepository, EventRepository
from nexus.rag.retriever import HybridRetriever
from nexus.schemas.tenancy import Principal

#: Hard ceiling on supervisor loop iterations -- a runaway plan must terminate.
MAX_ITERATIONS = 8


@dataclass
class AgentDeps:
    """Everything the nodes need, constructed once per process."""

    gateway: ModelGateway
    orchestrator: MultiModelOrchestrator
    retriever: HybridRetriever
    tools: ToolClient
    approvals: ApprovalRepository
    events: EventRepository
    settings: Settings
    db: Database
    #: Extra services forwarded into tool contexts (e.g. connectors).
    services: dict[str, Any]

    @classmethod
    def build(
        cls,
        *,
        settings: Settings | None = None,
        db: Database | None = None,
        gateway: ModelGateway | None = None,
        retriever: HybridRetriever | None = None,
        tools: ToolClient | None = None,
        corpus_dir: str | None = None,
    ) -> "AgentDeps":
        """Compose the default dependency graph.

        Ingests the sample corpus unless a pre-populated retriever is supplied,
        so a caller gets a working runtime from one call.
        """
        settings = settings or get_settings()
        db = db or get_database()
        gateway = gateway or ModelGateway(settings=settings, db=db)

        if retriever is None:
            retriever = HybridRetriever(settings=settings)
            retriever.ingest_directory(
                corpus_dir or settings.resolve_path("data/sample_docs")
            )

        services: dict[str, Any] = {"retriever": retriever}
        tools = tools or ToolClient(services=services)
        # Keep the tool client's service map pointed at the same retriever even
        # when a pre-built client was injected.
        tools.services.setdefault("retriever", retriever)

        return cls(
            gateway=gateway,
            orchestrator=MultiModelOrchestrator(gateway),
            retriever=retriever,
            tools=tools,
            approvals=ApprovalRepository(db),
            events=EventRepository(db),
            settings=settings,
            db=db,
            services=services,
        )


def principal_from_state(state: AgentState) -> Principal:
    """Rebuild the calling principal from persisted state fields.

    Reconstruction (rather than carrying the object) is what lets a run resume
    in a fresh process after a human approval and still execute under exactly
    the identity and scopes it started with.
    """
    return Principal(
        principal_id=state.get("principal_id", "unknown"),
        tenant_id=state.get("tenant_id", "unknown"),
        display_name=state.get("principal_id", "unknown"),
        role=state.get("principal_role", "unknown"),
        groups=list(state.get("principal_groups", [])),
        scopes=list(state.get("principal_scopes", [])),
    )


def current_plan_step(state: AgentState) -> dict[str, Any] | None:
    """The plan step the supervisor is currently executing, if any."""
    plan = state.get("plan") or []
    index = int(state.get("current_step", 0))
    if 0 <= index < len(plan):
        return plan[index]
    return None
