"""Citation grounding validation.

An answer is only useful in an enterprise setting if every factual claim is
traceable to a document the caller was allowed to read. This module turns that
requirement into two measurable numbers:

**Coverage** - the fraction of claim sentences that carry a citation marker.
A claim sentence is one that asserts something factual; interrogatives,
explicit refusals and hedging boilerplate ("verify before issue") are excluded
so a well-behaved answer is not punished for its caveats.

**Faithfulness** - for each cited sentence, the proportion of its content words
that actually appear in the excerpt it cites, averaged across sentences. This
catches the failure mode citations are supposed to prevent: a real marker
attached to a claim the source does not support.

Both are computed locally with no model call, so grounding checks are free,
deterministic, and run on every single response rather than on a sample.
"""

from __future__ import annotations

import re

from nexus.observability import get_logger
from nexus.schemas.rag import Citation, GroundingReport

log = get_logger(__name__)

_MARKER_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[\-\./][a-z0-9]+)*")

_STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "then", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "their", "there", "here", "which", "who", "what", "when", "where", "why", "how", "all", "any", "both", "each", "more", "most", "other", "some", "such", "no", "not", "only", "own", "same", "so", "too", "very", "can", "will", "just", "should", "now", "shall", "may", "might", "must", "would", "could", "do", "does", "did", "have", "has", "had", "this", "that", "these", "those", "shall"]
)

# Sentences that make no factual claim and therefore need no citation.
_NON_CLAIM_PATTERNS = (
    "could not answer",
    "no documents matched",
    "insufficient evidence",
    "escalate to",
    "should be confirmed",
    "verify currency",
    "confirm applicability",
    "based on the retrieved documentation",
    "according to the governing documents",
    "the controlling references state",
    "per the cited source material",
)

#: Minimum share of a sentence's content words that must appear in its cited
#: excerpt for the sentence to count as faithful.
FAITHFULNESS_MATCH_FLOOR = 0.35


def _content_words(text: str) -> set[str]:
    stripped = _MARKER_RE.sub(" ", text.lower())
    return {w for w in _WORD_RE.findall(stripped) if w not in _STOPWORDS and len(w) > 2}


def split_claim_sentences(answer: str) -> list[str]:
    """Split an answer into sentences that make factual claims."""
    normalised = " ".join(answer.split())
    if not normalised:
        return []
    sentences = [s.strip() for s in _SENTENCE_RE.split(normalised) if s.strip()]
    claims: list[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if sentence.endswith("?"):
            continue
        if any(pattern in lowered for pattern in _NON_CLAIM_PATTERNS) and not _MARKER_RE.search(
            sentence
        ):
            continue
        if len(_content_words(sentence)) < 3:
            continue
        claims.append(sentence)
    return claims


def validate_grounding(
    answer: str,
    citations: list[Citation],
    *,
    require_citations: bool = True,
) -> GroundingReport:
    """Score ``answer`` against the evidence it claims to cite.

    Args:
        answer: the generated answer text, with ``[n]`` markers.
        citations: the citation records the markers refer to (marker order).
        require_citations: when ``False``, an uncited answer is still reported
            but not failed -- used for low-stakes conversational turns.

    Returns:
        A :class:`GroundingReport` with coverage, faithfulness, the markers used
        and the specific uncited claims.
    """
    claims = split_claim_sentences(answer)
    markers_used = sorted({int(m) for m in _MARKER_RE.findall(answer)})
    by_marker = {int(c.marker.strip("[]")): c for c in citations if c.marker.strip("[]").isdigit()}

    # --- Coverage ----------------------------------------------------------
    cited_claims: list[tuple[str, list[int]]] = []
    uncited: list[str] = []
    for sentence in claims:
        found = [int(m) for m in _MARKER_RE.findall(sentence)]
        if found:
            cited_claims.append((sentence, found))
        else:
            uncited.append(sentence[:200])

    coverage = len(cited_claims) / len(claims) if claims else 1.0

    # --- Faithfulness ------------------------------------------------------
    faithfulness_scores: list[float] = []
    for sentence, markers in cited_claims:
        sentence_words = _content_words(sentence)
        if not sentence_words:
            continue
        excerpt_words: set[str] = set()
        for marker in markers:
            citation = by_marker.get(marker)
            if citation is not None:
                excerpt_words |= _content_words(citation.excerpt)
        if not excerpt_words:
            faithfulness_scores.append(0.0)
            continue
        overlap = len(sentence_words & excerpt_words) / len(sentence_words)
        faithfulness_scores.append(overlap)

    faithfulness = (
        sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0
    )

    # --- Verdict -----------------------------------------------------------
    dangling = [m for m in markers_used if m not in by_marker]
    issues: list[str] = []
    if dangling:
        issues.append(f"answer cites markers with no matching evidence: {dangling}")

    unfaithful = sum(1 for s in faithfulness_scores if s < FAITHFULNESS_MATCH_FLOOR)
    if unfaithful:
        issues.append(f"{unfaithful} cited claim(s) poorly supported by their excerpt")

    has_text = bool(answer and answer.strip())
    # An *explicit* refusal is grounded by definition; an empty response is not
    # a refusal, it is a failure, and must never be reported as grounded.
    refusal = has_text and not claims and not markers_used
    if not has_text:
        grounded = False
        notes = "Answer was empty; nothing was produced to ground."
        coverage = 0.0
        faithfulness = 0.0
    elif refusal:
        grounded = True
        notes = "Answer declined to make claims; nothing to ground."
        coverage = 1.0
        faithfulness = 1.0
    elif not require_citations:
        grounded = not dangling
        notes = "Citations not required for this turn."
    else:
        grounded = bool(markers_used) and coverage >= 0.8 and not dangling
        notes = "; ".join(issues) if issues else "All claims carry resolvable citations."

    report = GroundingReport(
        grounded=grounded,
        citation_count=len(by_marker),
        cited_markers=[f"[{m}]" for m in markers_used],
        uncited_claims=uncited,
        coverage=round(min(1.0, coverage), 4),
        faithfulness=round(min(1.0, faithfulness), 4),
        notes=notes,
    )
    log.debug(
        "grounding.validated",
        grounded=report.grounded,
        coverage=report.coverage,
        faithfulness=report.faithfulness,
        claims=len(claims),
        uncited=len(uncited),
    )
    return report


def used_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    """Narrow a citation list to the markers the answer actually referenced.

    Prevents a response from shipping a long "sources" list the answer never
    used, which is a subtle way citation UIs end up overstating grounding.
    """
    markers = {int(m) for m in _MARKER_RE.findall(answer)}
    return [c for c in citations if c.marker.strip("[]").isdigit() and int(c.marker.strip("[]")) in markers]
