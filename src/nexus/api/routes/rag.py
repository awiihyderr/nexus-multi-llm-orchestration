"""Retrieval endpoints: hybrid search, document catalog and connector views.

The search endpoint returns the *per-retriever* scores and ranks alongside the
fused score, plus the count of chunks the ACL filter removed. That is more than
a search API usually exposes, and it is the point: it lets a reviewer verify
that both retrievers contributed and that permissions were applied, rather than
taking the ranking on trust.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from nexus.api.deps import CurrentPrincipal, RetrieverDep, bootstrap, require_scope
from nexus.errors import PermissionDeniedError, RetrievalError
from nexus.rag.retriever import AccessContext
from nexus.schemas.tenancy import Principal

router = APIRouter(prefix="/v1/rag", tags=["retrieval"])

SearchScope = Annotated[Principal, Depends(require_scope("rag:search"))]


class SearchRequest(BaseModel):
    """Hybrid search request."""

    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    domain: str | None = Field(
        default=None, description="architecture | engineering | permitting | sop"
    )
    dense_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override the hybrid blend: 1.0 = pure dense, 0.0 = pure BM25.",
    )


@router.post("/search", summary="ACL-filtered hybrid search")
def search(
    request: SearchRequest, principal: SearchScope, retriever: RetrieverDep
) -> dict[str, Any]:
    """Run BM25 + dense retrieval within the caller's permissions."""
    access = AccessContext.from_principal(principal)
    try:
        result = retriever.retrieve(
            request.query,
            access=access,
            top_k=request.top_k,
            dense_weight=request.dense_weight,
            domain=request.domain,
        )
    except RetrievalError as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc

    return {
        "query": result.query,
        "permission_scope": {
            "tenant_id": access.tenant_id,
            "role": access.role,
            "groups": list(access.groups),
        },
        "visible_chunks": result.total_candidates,
        "acl_filtered_chunks": result.acl_filtered_count,
        "dense_weight": result.dense_weight,
        "latency_ms": result.latency_ms,
        "hit_count": len(result.hits),
        "hits": [
            {
                "rank": index + 1,
                "doc_id": hit.document.doc_id,
                "title": hit.document.title,
                "section": hit.chunk.section,
                "version": hit.document.version,
                "classification": hit.document.acl.classification,
                "chunk_id": hit.chunk.chunk_id,
                "excerpt": hit.chunk.text[:400],
                "scores": {
                    "fused": hit.fused_score,
                    "dense": hit.dense_score,
                    "bm25": hit.lexical_score,
                },
                "ranks": {"dense": hit.dense_rank, "bm25": hit.lexical_rank},
                "retrievers": hit.retrievers,
            }
            for index, hit in enumerate(result.hits)
        ],
        "citations": [c.model_dump(mode="json") for c in result.citations()],
    }


@router.get("/documents", summary="Documents the caller may read")
def documents(principal: SearchScope, retriever: RetrieverDep) -> dict[str, Any]:
    """Document catalog filtered by tenant, role and ACL groups."""
    access = AccessContext.from_principal(principal)
    catalog = retriever.document_catalog(access)
    return {
        "tenant_id": access.tenant_id,
        "role": access.role,
        "groups": list(access.groups),
        "visible_documents": len(catalog),
        "total_documents_indexed": len(retriever.documents),
        "documents": catalog,
    }


@router.get("/documents/{doc_id}/versions", summary="Version history for a document")
def versions(doc_id: str, principal: CurrentPrincipal) -> dict[str, Any]:
    """Connector-reported version history, enforcing the tenant boundary."""
    connector = bootstrap().services.get("connector")
    if connector is None:  # pragma: no cover - always wired in bootstrap
        raise HTTPException(status_code=503, detail="No content connector configured")
    try:
        history = connector.list_versions(tenant_id=principal.tenant_id, doc_id=doc_id)
        acl = connector.get_permissions(tenant_id=principal.tenant_id, doc_id=doc_id)
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=exc.message) from exc
    except RetrievalError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc

    if not acl.permits(
        tenant_id=principal.tenant_id, role=principal.role, groups=list(principal.groups)
    ):
        raise HTTPException(
            status_code=403,
            detail=f"Principal is not permitted to read document '{doc_id}'",
        )

    return {
        "doc_id": doc_id,
        "current_version": next((v.version for v in history if v.is_current), None),
        "version_count": len(history),
        "versions": [v.to_dict() for v in history],
        "acl": acl.model_dump(mode="json"),
    }


@router.get("/index/stats", summary="Retrieval index statistics")
def index_stats(retriever: RetrieverDep) -> dict[str, Any]:
    """Backend, dimensionality, chunk counts and fusion configuration."""
    return retriever.stats()


@router.get("/connectors", summary="Connector health and Graph mapping")
def connectors(
    principal: CurrentPrincipal,
    include_graph_sample: Annotated[bool, Query()] = False,
) -> dict[str, Any]:
    """Connector inventory, plus an optional Graph-shaped response sample."""
    services = bootstrap().services
    payload: dict[str, Any] = {
        "sharepoint_mock": services["connector"].health(),
        "m365_graph_mock": services["graph"].health(),
    }
    if include_graph_sample:
        payload["graph_drive_items_sample"] = services["graph"].list_drive_items(
            tenant_id=principal.tenant_id
        )
    return payload
