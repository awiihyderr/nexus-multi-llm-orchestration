"""Pluggable embedding layer.

The default implementation is a **deterministic hashing embedder**, not a neural
model. That is a deliberate architectural choice for this build:

* it needs no embedding API, so the corpus can be re-indexed any number of times
  at exactly ``$0.00`` -- which is what keeps the whole project inside the
  budget ceiling;
* it is byte-for-byte reproducible, so retrieval rankings are stable and the
  eval suite can assert on them;
* it is honest about what it is -- a lexical-semantic signal (word unigrams,
  bigrams and character trigrams in a hashed vector space), *not* a transformer
  embedding.

Because it hashes character trigrams alongside words, it generalises past exact
token matching (``setback`` / ``setbacks`` / ``set-back`` land near each other),
which is what makes it a genuinely complementary signal to BM25 in the hybrid
retriever rather than a duplicate of it.

Swapping in real embeddings is a one-class change: implement :class:`Embedder`
(e.g. an OpenRouter or ``sentence-transformers`` backend) and pass it to the
vector store. Nothing else in the system knows the difference.
"""

from __future__ import annotations

import hashlib
import math
import re
from itertools import pairwise
from typing import Protocol, Sequence, runtime_checkable

_WORD_RE = re.compile(r"[a-z0-9]+(?:[\-\./][a-z0-9]+)*")

# Domain stopwords: common English function words plus boilerplate that appears
# in nearly every engineering document and therefore carries no retrieval signal.
_STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "then", "else", "than", "that", "this", "these", "those", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are", "was", "were", "be", "been", "being", "am", "it", "its", "it's", "their", "there", "here", "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "too", "very", "can", "will", "just", "should", "now", "shall", "may", "might", "must", "would", "could", "do", "does", "did", "doing", "have", "has", "had", "having"]
)


@runtime_checkable
class Embedder(Protocol):
    """Minimal embedding interface the vector store depends on."""

    dim: int

    def embed(self, text: str) -> list[float]:
        """Embed one string into a unit-length vector of length ``dim``."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many strings."""
        ...


def _tokens(text: str) -> list[str]:
    """Lower-cased content tokens with stopwords removed."""
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    """Map a feature to a bucket index and a sign (the hashing-trick signed hash).

    Signed hashing keeps collisions from systematically inflating similarity:
    two unrelated features that land in the same bucket cancel roughly half the
    time instead of always adding.
    """
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, 1.0 if (value >> 63) & 1 else -1.0


class HashingEmbedder:
    """Deterministic feature-hashing embedder (words + bigrams + char trigrams)."""

    #: Relative contribution of each feature family.
    WORD_WEIGHT = 1.0
    BIGRAM_WEIGHT = 0.6
    TRIGRAM_WEIGHT = 0.35

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("embedding dim must be >= 32")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        """Embed ``text`` into an L2-normalised vector."""
        vector = [0.0] * self.dim
        tokens = _tokens(text)
        if not tokens:
            return vector

        # 1. Word unigrams, sublinear term frequency (damps repeated jargon).
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            idx, sign = _bucket(f"w:{token}", self.dim)
            vector[idx] += sign * self.WORD_WEIGHT * (1.0 + math.log(count))

        # 2. Adjacent word bigrams (captures phrases like "lateral system").
        for left, right in pairwise(tokens):
            idx, sign = _bucket(f"b:{left}_{right}", self.dim)
            vector[idx] += sign * self.BIGRAM_WEIGHT

        # 3. Character trigrams over each word (morphological generalisation).
        for token in counts:
            padded = f"^{token}$"
            for i in range(len(padded) - 2):
                idx, sign = _bucket(f"c:{padded[i : i + 3]}", self.dim)
                vector[idx] += sign * self.TRIGRAM_WEIGHT

        return _l2_normalise(vector)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def _l2_normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors (dot product when both are unit-length)."""
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} != {len(b)}")
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)
