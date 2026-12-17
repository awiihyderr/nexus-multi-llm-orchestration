"""Evaluation case schema and loader.

Cases are declarative JSON, not code, for three reasons: a non-engineer can add
one, the suite diffs cleanly in review, and the harness cannot accidentally
encode its own expectations in Python.

Five case types, each targeting one failure mode the system is supposed to
prevent:

``routing``
    Does the router pick an appropriate model for a declared task/latency/cost
    profile? Asserted on *properties* (free tier, latency class, minimum
    quality) rather than exact slugs, so the suite does not break every time
    the catalog is re-priced.

``rag``
    Does retrieval surface the right documents, and is the answer's citation
    coverage and faithfulness above threshold?

``tool``
    Does the agent select the right MCP tool, and does the tool return the
    expected field values?

``hitl``
    Does a high-risk request pause, propose the right action, and execute (or
    not) according to the human decision?

``acl``
    Can a principal reach evidence they are not entitled to? Expressed as
    ``forbidden_docs`` -- the case fails if any appears.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

CaseType = Literal["routing", "rag", "tool", "hitl", "acl"]

CASES_DIR = Path(__file__).resolve().parent / "cases"


class RoutingExpectation(BaseModel):
    """Properties the selected model must have."""

    must_be_free: bool | None = None
    latency_class: str | None = None
    min_quality: int | None = None
    must_support_task: bool = Field(
        default=False, description="Selected model must list the task type as a strength."
    )
    expect_rejections: bool = Field(
        default=False, description="At least one candidate must have been rejected."
    )
    forbidden_models: list[str] = Field(default_factory=list)


class RagExpectation(BaseModel):
    """Retrieval and grounding thresholds."""

    expect_docs: list[str] = Field(
        default_factory=list, description="Every one of these must appear in the citations."
    )
    expect_any_docs: list[str] = Field(
        default_factory=list, description="At least one of these must appear."
    )
    forbidden_docs: list[str] = Field(default_factory=list)
    min_citations: int = 1
    min_coverage: float = 0.8
    min_faithfulness: float = 0.4
    require_validated: bool = True


class ToolExpectation(BaseModel):
    """Tool selection and result expectations."""

    expect_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    result_contains: dict[str, Any] = Field(
        default_factory=dict,
        description="field path -> expected value, checked on the tool result.",
    )
    expect_ok: bool = True


class HitlExpectation(BaseModel):
    """Approval-gate behaviour."""

    expect_status: str = "awaiting_approval"
    expect_action_type: str | None = None
    expect_reversible: bool | None = None
    decision: Literal["approve", "reject", "edit", "none"] = "none"
    edited_payload: dict[str, Any] | None = None
    expect_final_status: str | None = None
    expect_executed: bool | None = None
    expect_result_contains: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """One evaluation case."""

    case_id: str
    type: CaseType
    description: str
    api_key: str = "nexus-demo-acme-lead"

    # Agent / retrieval inputs
    query: str = ""
    pattern: str = "independent"
    domain_hint: str | None = None
    allow_actions: bool = True
    require_free: bool = False
    max_output_tokens: int | None = 256

    # Routing inputs
    task_type: str = "reasoning"
    latency_class: str = "standard"
    prompt_tokens: int = 600

    # Direct tool inputs (``tool`` cases may call a tool without the agent)
    tool: str | None = None
    tool_arguments: dict[str, Any] = Field(default_factory=dict)

    # Expectations (exactly one is used, per ``type``)
    routing: RoutingExpectation | None = None
    rag: RagExpectation | None = None
    tool_expect: ToolExpectation | None = None
    hitl: HitlExpectation | None = None
    acl: RagExpectation | None = None

    tags: list[str] = Field(default_factory=list)


def load_cases(directory: Path | str | None = None) -> list[EvalCase]:
    """Load and validate every case file, sorted for a stable report order."""
    root = Path(directory) if directory else CASES_DIR
    cases: list[EvalCase] = []
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload["cases"] if isinstance(payload, dict) else payload
        cases.extend(EvalCase.model_validate(entry) for entry in entries)

    seen: set[str] = set()
    for case in cases:
        if case.case_id in seen:
            raise ValueError(f"Duplicate eval case id: {case.case_id}")
        seen.add(case.case_id)
    return cases
