"""NEXUS - Enterprise Multi-LLM Orchestration & Agent Runtime Platform.

Layering (strict, inward-pointing dependencies)::

    api/          FastAPI transport, auth, request/response mapping
      agents/     LangGraph stateful multi-agent runtime (the orchestrator)
        gateway/  model-agnostic LLM routing, metering, budget enforcement
        rag/      hybrid retrieval + citation grounding
        mcp_layer/ MCP server/client tool plane
        connectors/ enterprise system adapters (M365/SharePoint mocks)
          tenancy/     tenant + role resolution
          persistence/ SQLite/Postgres-ready stores
          observability/ structured logging, trace/span IDs, metrics

Nothing in an inner layer imports from an outer one.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
