"""Heading-aware document chunking.

Chunking strategy matters for *citation quality*, not just retrieval quality: a
citation is only auditable if a human can open the source and find the cited
text where the citation says it is. So chunks are split on Markdown headings
first and only then packed to a token budget, which means every chunk carries a
real section path (``4.2 Lateral Systems``) rather than an opaque offset.

Overlap is applied in whole sentences so a claim split across a boundary still
appears intact in one of the two chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nexus.schemas.rag import DocumentChunk

_HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(])")

DEFAULT_TARGET_TOKENS = 180
DEFAULT_OVERLAP_SENTENCES = 1
MIN_CHUNK_CHARS = 40


def estimate_tokens(text: str) -> int:
    """Stable ~4-characters-per-token estimate (matches the gateway's estimator)."""
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class Section:
    """A heading-delimited region of a document."""

    path: str
    body: str


def split_sections(markdown: str) -> list[Section]:
    """Split Markdown into sections, each labelled with its heading path.

    The heading path accumulates ancestors (``3 Loads > 3.1 Wind``) so a chunk's
    ``section`` field is unambiguous even when sub-headings repeat across a doc.
    """
    matches = list(_HEADING_RE.finditer(markdown))
    if not matches:
        body = markdown.strip()
        return [Section(path="Document body", body=body)] if body else []

    sections: list[Section] = []
    preamble = markdown[: matches[0].start()].strip()
    if preamble:
        sections.append(Section(path="Preamble", body=preamble))

    stack: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        level = len(match.group("hashes"))
        title = match.group("title").strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = " > ".join(t for _, t in stack)

        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = markdown[match.end() : end].strip()
        if body:
            sections.append(Section(path=path, body=body))
    return sections


def split_sentences(text: str) -> list[str]:
    """Conservative sentence splitter (keeps decimal numbers and codes intact)."""
    normalised = " ".join(text.split())
    if not normalised:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(normalised) if s.strip()]


def chunk_document(
    *,
    doc_id: str,
    markdown: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[DocumentChunk]:
    """Chunk a Markdown document into retrievable, citable slices.

    Args:
        doc_id: owning document identifier (becomes part of each ``chunk_id``).
        markdown: raw document body (front matter already stripped).
        target_tokens: soft size budget per chunk.
        overlap_sentences: trailing sentences repeated into the next chunk.

    Returns:
        Ordered chunks with stable ``chunk_id`` values of the form
        ``{doc_id}::c{ordinal:03d}``.
    """
    chunks: list[DocumentChunk] = []
    ordinal = 0

    for section in split_sections(markdown):
        sentences = split_sentences(section.body)
        if not sentences:
            continue

        buffer: list[str] = []
        buffer_tokens = 0

        def flush(buf: list[str], path: str) -> None:
            """Emit a chunk. ``path`` is passed explicitly rather than captured
            from the enclosing loop, so the binding cannot drift."""
            nonlocal ordinal
            text = " ".join(buf).strip()
            if len(text) < MIN_CHUNK_CHARS:
                return
            ordinal += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::c{ordinal:03d}",
                    doc_id=doc_id,
                    section=path,
                    ordinal=ordinal,
                    text=text,
                    token_estimate=estimate_tokens(text),
                )
            )

        for sentence in sentences:
            sentence_tokens = estimate_tokens(sentence)
            if buffer and buffer_tokens + sentence_tokens > target_tokens:
                flush(buffer, section.path)
                # Carry the tail forward so cross-boundary claims stay intact.
                carry = buffer[-overlap_sentences:] if overlap_sentences > 0 else []
                buffer = [*carry, sentence]
                buffer_tokens = sum(estimate_tokens(s) for s in buffer)
            else:
                buffer.append(sentence)
                buffer_tokens += sentence_tokens

        if buffer:
            flush(buffer, section.path)

    return chunks
