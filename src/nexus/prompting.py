"""Shared prompt construction and context-block formatting.

This module is deliberately dependency-free (no gateway, no rag imports) because
*both* sides of the system need to agree on one wire format for retrieved
context:

* the agent nodes **render** retrieved chunks into a prompt, and
* the deterministic mock provider **parses** that same block back out so it can
  produce genuinely grounded, citation-bearing answers offline.

Keeping the format in one place is what makes ``MOCK_LLM=true`` a faithful
stand-in rather than a canned string.

Wire format::

    <context>
    [1] doc=ARCH-001 | section=4.2 Lateral Systems | version=v3.1
    Buildings over 20 m shall use a dual lateral system...

    [2] doc=SOP-014 | section=Step 3 | version=v1.4
    The reviewing engineer must sign off...
    </context>
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CONTEXT_OPEN = "<context>"
CONTEXT_CLOSE = "</context>"

#: Delimiters around the caller's own words in a planner prompt. The planner
#: prompt also lists the available tools, and those tool names would otherwise
#: be indistinguishable from the user's request to anything doing keyword
#: analysis on the prompt (notably the deterministic offline provider).
REQUEST_OPEN = "<request>"
REQUEST_CLOSE = "</request>"

_BLOCK_RE = re.compile(
    r"\[(?P<marker>\d+)\]\s*doc=(?P<doc_id>[^|\n]+)\|\s*section=(?P<section>[^|\n]*)"
    r"\|\s*version=(?P<version>[^\n]*)\n(?P<text>.*?)(?=\n\[\d+\]\s*doc=|\Z)",
    re.DOTALL,
)


@dataclass(frozen=True)
class ContextEntry:
    """One numbered evidence block parsed back out of a prompt."""

    marker: int
    doc_id: str
    section: str
    version: str
    text: str

    def first_sentence(self, max_chars: int = 220) -> str:
        """Leading sentence of the excerpt, used to build grounded answers.

        Over-long sentences are truncated at a word boundary rather than
        mid-token, and any trailing connective is dropped, so the result reads
        as a complete clause instead of a severed fragment.
        """
        cleaned = " ".join(self.text.split())
        if not cleaned:
            return ""
        match = re.search(r"(.+?[.;:])(\s|$)", cleaned)
        sentence = (match.group(1) if match else cleaned).strip()
        if len(sentence) <= max_chars:
            return sentence

        clipped = sentence[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
        words = clipped.split()
        # A sentence that ends on a connective ("and", "the", "a") reads as cut
        # off; dropping it leaves a clause that stands on its own.
        while words and words[-1].lower() in {
            "and", "or", "the", "a", "an", "of", "in", "on", "at", "to", "for",
            "with", "by", "from", "as", "that", "which",
        }:
            words.pop()
        return " ".join(words).rstrip(" ,;:")


def render_context(entries: list[dict[str, str]]) -> str:
    """Render retrieved chunks into the canonical ``<context>`` block.

    Args:
        entries: dicts with ``doc_id``, ``section``, ``version`` and ``text``.
            An optional ``marker`` pins the number used for that entry. That
            matters for multi-step plans: each step must reuse the marker its
            evidence already has, or a marker written in step 1 would resolve to
            a different document by step 3.

    Returns:
        The formatted block, or an empty string when there is no evidence.
    """
    if not entries:
        return ""
    lines: list[str] = [CONTEXT_OPEN]
    for i, entry in enumerate(entries, start=1):
        raw_marker = entry.get("marker")
        marker = str(raw_marker).strip("[]") if raw_marker not in (None, "") else str(i)
        lines.append(
            f"[{marker}] doc={entry.get('doc_id', 'unknown')} | "
            f"section={entry.get('section', '')} | "
            f"version={entry.get('version', '')}"
        )
        lines.append(" ".join(str(entry.get("text", "")).split()))
        lines.append("")
    lines.append(CONTEXT_CLOSE)
    return "\n".join(lines)


def parse_context(prompt: str) -> list[ContextEntry]:
    """Extract the numbered evidence blocks from a rendered prompt."""
    start = prompt.find(CONTEXT_OPEN)
    end = prompt.find(CONTEXT_CLOSE)
    if start == -1 or end == -1 or end < start:
        return []
    body = prompt[start + len(CONTEXT_OPEN) : end]
    return [
        ContextEntry(
            marker=int(match.group("marker")),
            doc_id=match.group("doc_id").strip(),
            section=match.group("section").strip(),
            version=match.group("version").strip(),
            text=" ".join(match.group("text").split()),
        )
        for match in _BLOCK_RE.finditer(body)
    ]


def render_request(text: str) -> str:
    """Wrap the caller's request in its delimiters."""
    return "\n".join([REQUEST_OPEN, text.strip(), REQUEST_CLOSE])


def parse_request(prompt: str) -> str:
    """Extract the caller's own words from a prompt, excluding instructions.

    Returns an empty string when the delimiters are absent, which callers treat
    as "fall back to the whole prompt".
    """
    start = prompt.find(REQUEST_OPEN)
    end = prompt.find(REQUEST_CLOSE)
    if start == -1 or end == -1 or end < start:
        return ""
    return prompt[start + len(REQUEST_OPEN) : end].strip()


# --- System prompts ---------------------------------------------------------

GROUNDING_RULES = (
    "Grounding rules you MUST follow:\n"
    "1. Use ONLY the numbered evidence in the <context> block. Never rely on "
    "prior knowledge for factual claims.\n"
    "2. Attach a citation marker such as [1] to EVERY sentence that makes a "
    "factual claim. A sentence with no supporting evidence must be omitted.\n"
    "3. If the evidence is insufficient, say so explicitly instead of guessing.\n"
    "4. Never invent document IDs, section numbers or version strings."
)

PLANNER_SYSTEM = (
    "You are the Planner agent in an enterprise engineering AI platform. "
    "Decompose the user's request into the smallest sufficient set of steps, "
    "assign each step to the right domain specialist, and flag any step that "
    "would cause an external side effect.\n\n"
    "Respond with STRICT JSON only, no prose, matching this shape:\n"
    '{"intent": "<short label>", "domain": "architecture|engineering|permitting|sop|general",'
    ' "risk": "low|medium|high|critical", "requires_action": true|false,'
    ' "action_type": "<snake_case action or empty>",'
    ' "steps": [{"description": "...", "assigned_agent":'
    ' "architecture_specialist|engineering_specialist|permitting_specialist|sop_specialist",'
    ' "task_type": "reasoning|summarization|extraction|classification|drafting",'
    ' "requires_retrieval": true|false, "tool_calls": ["<mcp tool name>"]}]}'
)

SUPERVISOR_SYSTEM = (
    "You are the Routing Supervisor. Given a plan step, decide which domain "
    "specialist should execute it and which MCP tools it needs. "
    'Respond with STRICT JSON: {"assigned_agent": "...", "tool_calls": ["..."], '
    '"reason": "..."}'
)

VALIDATOR_SYSTEM = (
    "You are the Reviewer/Validator agent. You receive a draft answer, the "
    "evidence it was built from, and (optionally) a second model's independent "
    "answer. Decide whether the draft is faithful to the evidence and properly "
    "cited.\n\n"
    'Respond with STRICT JSON: {"approved": true|false, "confidence": 0.0-1.0, '
    '"issues": ["..."], "verdict": "<one sentence>"}'
)


def specialist_system(agent_role: str, domain: str) -> str:
    """System prompt for a domain specialist agent."""
    titles = {
        "architecture_specialist": "Architecture Specialist (building design, codes, spatial standards)",
        "engineering_specialist": "Engineering Specialist (structural, MEP, loads, tolerances)",
        "permitting_specialist": "Permitting Specialist (jurisdictional approvals, submittals, zoning)",
        "sop_specialist": "SOP Specialist (standard operating procedures, QA workflows)",
    }
    title = titles.get(agent_role, "Domain Specialist")
    return (
        f"You are the {title} in an enterprise engineering AI platform. "
        f"Domain context: {domain}. Answer precisely and concisely for a "
        f"professional audience.\n\n{GROUNDING_RULES}"
    )


def build_specialist_prompt(
    *, question: str, context_entries: list[dict[str, str]], step_description: str = ""
) -> str:
    """User-turn content for a specialist: task, evidence, then the question."""
    sections: list[str] = []
    if step_description:
        sections.append(f"Assigned step: {step_description}")
    context = render_context(context_entries)
    if context:
        sections.append(context)
    else:
        sections.append(
            f"{CONTEXT_OPEN}\n(no documents matched this query under the "
            f"caller's permissions)\n{CONTEXT_CLOSE}"
        )
    sections.append(f"Question: {question}")
    sections.append(
        "Write the answer now. Cite every factual sentence with its evidence "
        "marker, e.g. [1]."
    )
    return "\n\n".join(sections)
