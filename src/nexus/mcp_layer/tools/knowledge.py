"""Project-knowledge search tool (ACL-aware RAG exposed over MCP).

This is the tool that makes the MCP plane genuinely enterprise-grade rather than
a toy: it exposes hybrid retrieval *through* the caller's permission context.
The retriever is injected via :attr:`ToolContext.services`, and the ACL scope is
derived from the calling principal -- never from the tool arguments. A caller
therefore cannot widen their own visibility by passing a different tenant or
group in the payload, which is the obvious attack on a naive "search" tool.
"""

from __future__ import annotations

from typing import Any

from nexus.errors import ToolExecutionError
from nexus.mcp_layer.registry import ToolContext, ToolDefinition
from nexus.schemas.common import RiskTier

DOMAINS = ["architecture", "engineering", "permitting", "sop", "general"]


def search_project_knowledge(
    arguments: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    """Hybrid-search the document corpus within the caller's permissions."""
    retriever = context.services.get("retriever")
    if retriever is None:
        raise ToolExecutionError(
            "Knowledge search is unavailable: no retriever was injected into the "
            "tool context",
            tool="search_project_knowledge",
        )

    from nexus.rag.retriever import AccessContext

    query = str(arguments["query"]).strip()
    top_k = int(arguments.get("top_k", 5))
    domain = arguments.get("domain")
    if domain in (None, "", "general"):
        domain = None

    # Permission scope comes from the authenticated principal, never from args.
    access = AccessContext.from_principal(context.principal)
    result = retriever.retrieve(query, access=access, top_k=top_k, domain=domain)

    return {
        "query": query,
        "domain": domain or "all",
        "result_count": len(result.hits),
        "visible_chunks": result.total_candidates,
        "acl_filtered_chunks": result.acl_filtered_count,
        "latency_ms": result.latency_ms,
        "results": [
            {
                "doc_id": hit.document.doc_id,
                "title": hit.document.title,
                "section": hit.chunk.section,
                "version": hit.document.version,
                "classification": hit.document.acl.classification,
                "source_system": hit.document.source_system,
                "source_path": hit.document.source_path,
                "excerpt": hit.chunk.text[:400],
                "scores": {
                    "fused": hit.fused_score,
                    "dense": hit.dense_score,
                    "bm25": hit.lexical_score,
                },
                "retrievers": hit.retrievers,
            }
            for hit in result.hits
        ],
        "permission_scope": {
            "tenant_id": access.tenant_id,
            "role": access.role,
            "groups": list(access.groups),
        },
    }


def list_available_documents(
    arguments: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    """Enumerate the documents the caller is permitted to see."""
    retriever = context.services.get("retriever")
    if retriever is None:
        raise ToolExecutionError(
            "Document catalog is unavailable: no retriever was injected",
            tool="list_available_documents",
        )

    from nexus.rag.retriever import AccessContext

    access = AccessContext.from_principal(context.principal)
    catalog = retriever.document_catalog(access)
    domain = arguments.get("domain")
    if domain and domain != "general":
        catalog = [d for d in catalog if d.get("domain") == domain]
    return {
        "tenant_id": access.tenant_id,
        "role": access.role,
        "document_count": len(catalog),
        "documents": catalog,
    }


def definitions() -> list[ToolDefinition]:
    """Tool definitions contributed by this module."""
    return [
        ToolDefinition(
            name="search_project_knowledge",
            title="Search project knowledge base",
            description=(
                "Hybrid (BM25 + dense) search across architecture, engineering, "
                "permitting and SOP documents. Results are filtered to the "
                "caller's tenant, role and ACL groups, and every result carries "
                "its document id, section and version for citation."
            ),
            input_schema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": False,
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "minLength": 3, "maxLength": 1000},
                    "domain": {
                        "type": "string",
                        "enum": DOMAINS,
                        "description": "Restrict the search to one document domain.",
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
            },
            handler=search_project_knowledge,
            required_scopes=("rag:search",),
            risk=RiskTier.LOW,
            read_only=True,
        ),
        ToolDefinition(
            name="list_available_documents",
            title="List readable documents",
            description=(
                "List the controlled documents the caller is permitted to read, "
                "with domain, version and classification. Useful for scoping a "
                "question before searching."
            ),
            input_schema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "domain": {"type": "string", "enum": DOMAINS},
                },
            },
            handler=list_available_documents,
            required_scopes=("rag:search",),
            risk=RiskTier.LOW,
            read_only=True,
        ),
    ]
