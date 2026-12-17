"""Agentic RAG: hybrid retrieval, ACL enforcement and citation grounding."""

from nexus.rag.chunking import chunk_document, split_sections
from nexus.rag.corpus import LoadedDocument, corpus_stats, load_corpus, load_document
from nexus.rag.embeddings import Embedder, HashingEmbedder, cosine_similarity
from nexus.rag.grounding import used_citations, validate_grounding
from nexus.rag.lexical import BM25Index, tokenize
from nexus.rag.retriever import AccessContext, HybridRetriever
from nexus.rag.vector_store import InMemoryVectorStore, VectorRecord, VectorStore

__all__ = [
    "AccessContext",
    "BM25Index",
    "Embedder",
    "HashingEmbedder",
    "HybridRetriever",
    "InMemoryVectorStore",
    "LoadedDocument",
    "VectorRecord",
    "VectorStore",
    "chunk_document",
    "corpus_stats",
    "cosine_similarity",
    "load_corpus",
    "load_document",
    "split_sections",
    "tokenize",
    "used_citations",
    "validate_grounding",
]
