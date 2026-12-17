"""Vector store abstraction with an in-memory implementation.

The interface is modelled directly on what ``pgvector`` supports, so the
PostgreSQL migration is mechanical rather than a rewrite:

===========================  =========================================
:class:`VectorStore` method  pgvector equivalent
===========================  =========================================
``upsert``                   ``INSERT ... ON CONFLICT DO UPDATE``
``search`` (+ ``where``)     ``SELECT ... WHERE tenant_id = $1 AND ...
                             ORDER BY embedding <=> $2 LIMIT $3``
``delete_document``          ``DELETE FROM chunks WHERE doc_id = $1``
===========================  =========================================

Critically, ``search`` takes a **pre-filter predicate**. ACL enforcement happens
inside the similarity scan, not as a post-processing pass over the results, so an
unauthorised chunk can never occupy a slot in the top-k (which would otherwise
silently reduce recall for the caller *and* leak the existence of the document
through a rank gap).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Iterable, Protocol

from nexus.rag.embeddings import Embedder, HashingEmbedder, cosine_similarity
from nexus.schemas.rag import DocumentChunk, DocumentMeta


@dataclass
class VectorRecord:
    """One indexed chunk: its vector, its text and its governing document."""

    chunk: DocumentChunk
    document: DocumentMeta
    embedding: list[float] = field(repr=False)


class VectorStore(Protocol):
    """Storage/retrieval contract for dense similarity search."""

    def upsert(self, records: Iterable[VectorRecord]) -> int: ...

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        where: Callable[[VectorRecord], bool] | None = None,
    ) -> list[tuple[VectorRecord, float]]: ...

    def all_records(
        self, where: Callable[[VectorRecord], bool] | None = None
    ) -> list[VectorRecord]: ...

    def delete_document(self, doc_id: str) -> int: ...

    def count(self) -> int: ...


class InMemoryVectorStore:
    """Exact-search in-memory store.

    Exact brute-force cosine scan rather than an ANN index: the sample corpus is
    a few hundred chunks, where exact search is both faster and free of recall
    error. The ``where`` pre-filter keeps the scan tenant-scoped.
    """

    def __init__(self, embedder: Embedder | None = None, dim: int = 384) -> None:
        self.embedder: Embedder = embedder or HashingEmbedder(dim=dim)
        self._records: dict[str, VectorRecord] = {}
        self._lock = threading.RLock()

    # --- Writes -------------------------------------------------------------
    def upsert(self, records: Iterable[VectorRecord]) -> int:
        with self._lock:
            count = 0
            for record in records:
                self._records[record.chunk.chunk_id] = record
                count += 1
            return count

    def index_chunks(
        self, chunks: Iterable[DocumentChunk], documents: dict[str, DocumentMeta]
    ) -> int:
        """Embed and index chunks, resolving each to its document metadata."""
        records: list[VectorRecord] = []
        for chunk in chunks:
            document = documents.get(chunk.doc_id)
            if document is None:
                continue
            records.append(
                VectorRecord(
                    chunk=chunk,
                    document=document,
                    embedding=self.embedder.embed(f"{chunk.section}\n{chunk.text}"),
                )
            )
        return self.upsert(records)

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            victims = [cid for cid, r in self._records.items() if r.chunk.doc_id == doc_id]
            for cid in victims:
                del self._records[cid]
            return len(victims)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    # --- Reads --------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        where: Callable[[VectorRecord], bool] | None = None,
    ) -> list[tuple[VectorRecord, float]]:
        """Top-``top_k`` records by cosine similarity, ACL pre-filtered."""
        with self._lock:
            candidates = list(self._records.values())
        scored: list[tuple[VectorRecord, float]] = []
        for record in candidates:
            if where is not None and not where(record):
                continue
            scored.append((record, cosine_similarity(query_vector, record.embedding)))
        # Stable tie-break on chunk_id keeps rankings reproducible.
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk.chunk_id))
        return scored[:top_k]

    def all_records(
        self, where: Callable[[VectorRecord], bool] | None = None
    ) -> list[VectorRecord]:
        with self._lock:
            records = list(self._records.values())
        if where is None:
            return records
        return [r for r in records if where(r)]

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def stats(self) -> dict[str, object]:
        with self._lock:
            tenants: dict[str, int] = {}
            docs: set[str] = set()
            for record in self._records.values():
                tid = record.document.acl.tenant_id
                tenants[tid] = tenants.get(tid, 0) + 1
                docs.add(record.document.doc_id)
            return {
                "backend": "in_memory_exact",
                "embedder": type(self.embedder).__name__,
                "dim": self.embedder.dim,
                "chunks": len(self._records),
                "documents": len(docs),
                "chunks_by_tenant": tenants,
            }
