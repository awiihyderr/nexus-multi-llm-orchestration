"""Hybrid retriever: BM25 + dense similarity, fused and ACL-filtered.

Fusion
------
Two signals are combined with **Reciprocal Rank Fusion** blended against
normalised scores:

* RRF (``1 / (k + rank)``, ``k = 60``) is rank-based, so it is immune to the
  fact that BM25 scores are unbounded while cosine scores live in ``[-1, 1]``.
  That is the whole reason naive score addition fails at hybrid search.
* A normalised-score term preserves *margin* information that pure rank fusion
  throws away (a runaway top hit should stay a runaway top hit).

``HYBRID_DENSE_WEIGHT`` tilts the blend: ``1.0`` is pure dense, ``0.0`` is pure
lexical, ``0.5`` (default) weights them evenly.

Permissions
-----------
ACL evaluation is a **pre-filter passed into both retrievers**, so unauthorised
chunks are excluded from the candidate pool before ranking. The result object
reports ``acl_filtered_count`` so the effect is observable and testable, which
is how the same query demonstrably returns different evidence for an engineering
lead and an external contractor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from nexus.config import Settings, get_settings
from nexus.observability import get_logger, span
from nexus.observability.metrics import METRICS
from nexus.rag.corpus import LoadedDocument, corpus_stats, load_corpus
from nexus.rag.embeddings import Embedder, HashingEmbedder
from nexus.rag.lexical import BM25Index, LexicalRecord
from nexus.rag.vector_store import InMemoryVectorStore, VectorRecord
from nexus.schemas.rag import DocumentChunk, DocumentMeta, RetrievalHit, RetrievalResult
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

RRF_K = 60
RRF_WEIGHT = 0.6
SCORE_WEIGHT = 0.4


@dataclass(frozen=True)
class AccessContext:
    """The permission scope a retrieval runs under."""

    tenant_id: str
    role: str
    groups: tuple[str, ...]

    @classmethod
    def from_principal(cls, principal: Principal) -> "AccessContext":
        return cls(
            tenant_id=principal.tenant_id,
            role=principal.role,
            groups=tuple(principal.groups),
        )


class HybridRetriever:
    """Owns the corpus, both indexes, and the fused ACL-aware search."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder: Embedder = embedder or HashingEmbedder(dim=self.settings.embedding_dim)
        self.vector_store = InMemoryVectorStore(embedder=self.embedder)
        self.lexical_index = BM25Index()
        self.documents: dict[str, DocumentMeta] = {}
        self._loaded: list[LoadedDocument] = []

    # --- Indexing -----------------------------------------------------------
    def ingest_directory(self, directory: str | Path) -> dict[str, object]:
        """Load and index every document in ``directory``."""
        documents = load_corpus(directory)
        return self.ingest_documents(documents)

    def ingest_documents(self, documents: list[LoadedDocument]) -> dict[str, object]:
        """Index pre-parsed documents into both retrievers."""
        with span("rag.ingest", documents=len(documents)):
            self._loaded = documents
            self.documents = {d.meta.doc_id: d.meta for d in documents}
            chunks: list[DocumentChunk] = [c for d in documents for c in d.chunks]
            indexed_dense = self.vector_store.index_chunks(chunks, self.documents)
            indexed_lexical = self.lexical_index.index_chunks(chunks, self.documents)

        stats = corpus_stats(documents)
        stats.update({"indexed_dense": indexed_dense, "indexed_lexical": indexed_lexical})
        log.info("rag.indexed", **{k: v for k, v in stats.items() if not isinstance(v, dict)})
        return stats

    def clear(self) -> None:
        self.vector_store.clear()
        self.lexical_index.clear()
        self.documents.clear()
        self._loaded = []

    # --- Retrieval ----------------------------------------------------------
    def retrieve(
        self,
        query: str,
        *,
        access: AccessContext,
        top_k: int | None = None,
        candidate_k: int | None = None,
        dense_weight: float | None = None,
        domain: str | None = None,
    ) -> RetrievalResult:
        """Run hybrid retrieval under ``access``.

        Args:
            query: natural-language query.
            access: tenant/role/groups the search is permitted to see.
            top_k: number of fused hits to return.
            candidate_k: per-retriever candidate depth before fusion.
            dense_weight: override the configured dense/lexical blend.
            domain: optional domain restriction (architecture/permitting/...).

        Returns:
            A :class:`RetrievalResult` with fused hits, per-retriever scores and
            the count of chunks excluded by ACL evaluation.
        """
        top_k = top_k or self.settings.rag_top_k
        candidate_k = candidate_k or self.settings.rag_candidate_k
        weight = self.settings.hybrid_dense_weight if dense_weight is None else dense_weight
        started = time.perf_counter()

        total_indexed = self.vector_store.count()
        visible_chunk_ids = self._visible_chunk_ids(access, domain)
        acl_filtered = total_indexed - len(visible_chunk_ids)

        def allow_vector(record: VectorRecord) -> bool:
            return record.chunk.chunk_id in visible_chunk_ids

        def allow_lexical(record: LexicalRecord) -> bool:
            return record.chunk.chunk_id in visible_chunk_ids

        with span("rag.retrieve", query_chars=len(query), top_k=top_k):
            with span("rag.dense"):
                query_vector = self.embedder.embed(query)
                dense = self.vector_store.search(
                    query_vector, top_k=candidate_k, where=allow_vector
                )
            with span("rag.lexical"):
                lexical = self.lexical_index.search(
                    query, top_k=candidate_k, where=allow_lexical
                )
            hits = self._fuse(dense, lexical, weight=weight, top_k=top_k)

        latency_ms = (time.perf_counter() - started) * 1000.0
        METRICS.observe("rag_latency_ms", latency_ms)
        METRICS.increment("rag_queries_total", tenant=access.tenant_id)

        result = RetrievalResult(
            query=query,
            hits=hits,
            total_candidates=len(visible_chunk_ids),
            acl_filtered_count=acl_filtered,
            dense_weight=weight,
            latency_ms=round(latency_ms, 3),
        )
        log.info(
            "rag.retrieved",
            tenant_id=access.tenant_id,
            role=access.role,
            hits=len(hits),
            visible_chunks=len(visible_chunk_ids),
            acl_filtered=acl_filtered,
            latency_ms=result.latency_ms,
        )
        return result

    # --- Internals ----------------------------------------------------------
    def _visible_chunk_ids(self, access: AccessContext, domain: str | None) -> set[str]:
        """Chunk ids the caller is permitted to see (deny-by-default ACL)."""
        groups = list(access.groups)
        visible: set[str] = set()
        for record in self.vector_store.all_records():
            document = record.document
            if domain and document.domain != domain:
                continue
            if document.acl.permits(
                tenant_id=access.tenant_id, role=access.role, groups=groups
            ):
                visible.add(record.chunk.chunk_id)
        return visible

    def _fuse(
        self,
        dense: list[tuple[VectorRecord, float]],
        lexical: list[tuple[LexicalRecord, float]],
        *,
        weight: float,
        top_k: int,
    ) -> list[RetrievalHit]:
        """Blend RRF with normalised scores into one ranking."""
        dense_scores = {r.chunk.chunk_id: s for r, s in dense}
        lexical_scores = {r.chunk.chunk_id: s for r, s in lexical}
        dense_ranks = {r.chunk.chunk_id: i + 1 for i, (r, _) in enumerate(dense)}
        lexical_ranks = {r.chunk.chunk_id: i + 1 for i, (r, _) in enumerate(lexical)}

        norm_dense = _normalise(dense_scores)
        norm_lexical = _normalise(lexical_scores)

        by_id: dict[str, tuple[DocumentChunk, DocumentMeta]] = {}
        for record, _ in dense:
            by_id[record.chunk.chunk_id] = (record.chunk, record.document)
        for record, _ in lexical:
            by_id.setdefault(record.chunk.chunk_id, (record.chunk, record.document))

        hits: list[RetrievalHit] = []
        for chunk_id, (chunk, document) in by_id.items():
            dense_rank = dense_ranks.get(chunk_id)
            lexical_rank = lexical_ranks.get(chunk_id)

            rrf = 0.0
            if dense_rank is not None:
                rrf += weight * (1.0 / (RRF_K + dense_rank))
            if lexical_rank is not None:
                rrf += (1.0 - weight) * (1.0 / (RRF_K + lexical_rank))
            # Scale RRF into roughly [0, 1] so the two fusion terms are comparable.
            rrf_component = rrf * (RRF_K + 1)

            score_component = weight * norm_dense.get(chunk_id, 0.0) + (
                1.0 - weight
            ) * norm_lexical.get(chunk_id, 0.0)

            retrievers: list[str] = []
            if dense_rank is not None:
                retrievers.append("dense")
            if lexical_rank is not None:
                retrievers.append("bm25")

            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    document=document,
                    fused_score=round(
                        RRF_WEIGHT * rrf_component + SCORE_WEIGHT * score_component, 6
                    ),
                    dense_score=round(dense_scores.get(chunk_id, 0.0), 6),
                    lexical_score=round(lexical_scores.get(chunk_id, 0.0), 6),
                    dense_rank=dense_rank,
                    lexical_rank=lexical_rank,
                    retrievers=retrievers,
                )
            )

        hits.sort(key=lambda h: (-h.fused_score, h.chunk.chunk_id))
        return hits[:top_k]

    # --- Introspection ------------------------------------------------------
    def stats(self) -> dict[str, object]:
        return {
            "documents": len(self.documents),
            "dense": self.vector_store.stats(),
            "lexical": self.lexical_index.stats(),
            "dense_weight": self.settings.hybrid_dense_weight,
            "top_k": self.settings.rag_top_k,
            "candidate_k": self.settings.rag_candidate_k,
        }

    def document_catalog(self, access: AccessContext) -> list[dict[str, object]]:
        """Documents visible to ``access`` -- powers the demo UI's corpus panel."""
        visible: list[dict[str, object]] = []
        for document in sorted(self.documents.values(), key=lambda d: d.doc_id):
            if not document.acl.permits(
                tenant_id=access.tenant_id, role=access.role, groups=list(access.groups)
            ):
                continue
            visible.append(
                {
                    "doc_id": document.doc_id,
                    "title": document.title,
                    "domain": document.domain,
                    "version": document.version,
                    "classification": document.acl.classification,
                    "source_system": document.source_system,
                    "source_path": document.source_path,
                    "allowed_groups": document.acl.allowed_groups,
                    "allowed_roles": document.acl.allowed_roles,
                }
            )
        return visible


def _normalise(scores: dict[str, float]) -> dict[str, float]:
    """Min-max normalise a score map into ``[0, 1]`` (empty/flat maps -> 1.0)."""
    if not scores:
        return {}
    values = list(scores.values())
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return {k: 1.0 for k in scores}
    return {k: (v - low) / (high - low) for k, v in scores.items()}
