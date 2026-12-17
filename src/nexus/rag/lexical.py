"""BM25 Okapi lexical retrieval.

Implemented directly rather than pulled from a library for two reasons: the
index has to support the same **ACL pre-filter** contract as the vector store
(so unauthorised documents never affect the candidate set), and the IDF
statistics need to stay inspectable for the eval harness.

BM25 earns its place next to dense retrieval in this domain specifically because
engineering and permitting queries are full of exact identifiers -- ``ASCE
7-22``, ``Section 4.2``, ``IBC 1607``, ``SOP-014``. Those are precisely the
tokens a dense vector blurs and a lexical index nails.

Scoring (Robertson/Spärck Jones BM25 with the standard ``k1``/``b`` form)::

    score(q, d) = Σ_t  IDF(t) · ( f(t,d) · (k1 + 1) )
                            / ( f(t,d) + k1 · (1 - b + b · |d| / avgdl) )

    IDF(t) = ln( 1 + (N - n(t) + 0.5) / (n(t) + 0.5) )
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Iterable

from nexus.schemas.rag import DocumentChunk, DocumentMeta

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[\-\./][a-z0-9]+)*")

_STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "then", "else", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "their", "there", "here", "which", "who", "what", "when", "where", "why", "how", "all", "any", "both", "each", "more", "most", "other", "some", "such", "no", "not", "only", "own", "same", "so", "too", "very", "can", "will", "just", "should", "now", "shall", "may", "might", "must", "would", "could", "do", "does", "did", "have", "has", "had"]
)

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens, stopwords removed, identifiers preserved.

    Identifier-friendly: ``asce 7-22``, ``ibc-1607`` and ``v3.1`` survive as
    single tokens because the pattern allows internal ``-``, ``.`` and ``/``.
    """
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


@dataclass
class LexicalRecord:
    """One chunk in the lexical index with its term frequencies."""

    chunk: DocumentChunk
    document: DocumentMeta
    term_freqs: dict[str, int] = field(default_factory=dict, repr=False)
    length: int = 0


class BM25Index:
    """In-memory BM25 Okapi index with ACL pre-filtering."""

    def __init__(self, k1: float = K1, b: float = B) -> None:
        self.k1 = k1
        self.b = b
        self._records: dict[str, LexicalRecord] = {}
        self._doc_freq: dict[str, int] = {}
        self._total_length = 0
        self._lock = threading.RLock()

    # --- Writes -------------------------------------------------------------
    def index_chunks(
        self, chunks: Iterable[DocumentChunk], documents: dict[str, DocumentMeta]
    ) -> int:
        """Add chunks to the index (re-indexing an existing chunk_id replaces it)."""
        added = 0
        with self._lock:
            for chunk in chunks:
                document = documents.get(chunk.doc_id)
                if document is None:
                    continue
                if chunk.chunk_id in self._records:
                    self._remove_locked(chunk.chunk_id)
                # The section heading is indexed with the body so that queries
                # naming a section ("Section 4.2") match it lexically.
                tokens = tokenize(f"{chunk.section} {chunk.text}")
                freqs: dict[str, int] = {}
                for token in tokens:
                    freqs[token] = freqs.get(token, 0) + 1
                self._records[chunk.chunk_id] = LexicalRecord(
                    chunk=chunk, document=document, term_freqs=freqs, length=len(tokens)
                )
                for term in freqs:
                    self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
                self._total_length += len(tokens)
                added += 1
        return added

    def _remove_locked(self, chunk_id: str) -> None:
        record = self._records.pop(chunk_id, None)
        if record is None:
            return
        for term in record.term_freqs:
            remaining = self._doc_freq.get(term, 0) - 1
            if remaining <= 0:
                self._doc_freq.pop(term, None)
            else:
                self._doc_freq[term] = remaining
        self._total_length -= record.length

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            victims = [cid for cid, r in self._records.items() if r.chunk.doc_id == doc_id]
            for cid in victims:
                self._remove_locked(cid)
            return len(victims)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._doc_freq.clear()
            self._total_length = 0

    # --- Reads --------------------------------------------------------------
    @property
    def avg_doc_length(self) -> float:
        with self._lock:
            return self._total_length / len(self._records) if self._records else 0.0

    def idf(self, term: str) -> float:
        """Robertson/Spärck Jones IDF with the ``+0.5`` smoothing terms."""
        with self._lock:
            n_docs = len(self._records)
            doc_freq = self._doc_freq.get(term, 0)
        if n_docs == 0:
            return 0.0
        return math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def search(
        self,
        query: str,
        *,
        top_k: int,
        where: Callable[[LexicalRecord], bool] | None = None,
    ) -> list[tuple[LexicalRecord, float]]:
        """Top-``top_k`` chunks by BM25 score, ACL pre-filtered."""
        terms = tokenize(query)
        if not terms:
            return []
        avgdl = self.avg_doc_length or 1.0
        idfs = {term: self.idf(term) for term in set(terms)}

        with self._lock:
            candidates = list(self._records.values())

        scored: list[tuple[LexicalRecord, float]] = []
        for record in candidates:
            if where is not None and not where(record):
                continue
            score = 0.0
            for term in terms:
                freq = record.term_freqs.get(term)
                if not freq:
                    continue
                denominator = freq + self.k1 * (
                    1.0 - self.b + self.b * (record.length / avgdl)
                )
                score += idfs[term] * (freq * (self.k1 + 1.0)) / denominator
            if score > 0.0:
                scored.append((record, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk.chunk_id))
        return scored[:top_k]

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def stats(self) -> dict[str, object]:
        with self._lock:
            return {
                "backend": "bm25_okapi",
                "k1": self.k1,
                "b": self.b,
                "chunks": len(self._records),
                "vocabulary": len(self._doc_freq),
                "avg_doc_length": round(self.avg_doc_length, 2),
            }
