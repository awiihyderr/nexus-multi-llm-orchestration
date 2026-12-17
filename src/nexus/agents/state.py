"""LangGraph state schema for the enterprise agent workflow.

The state is a ``TypedDict`` with explicit reducers so concurrent and repeated
node executions compose predictably:

* **Accumulating channels** (``findings``, ``tool_invocations``,
  ``routing_decisions``, ``errors``) use list-append reducers, so a step can add
  to them without reading-then-writing the whole list -- which is what makes the
  supervisor loop safe to re-enter.
* **Usage** uses an additive reducer, so per-step token/cost records roll up into
  a correct run total even when steps execute out of order.
* **Everything else is last-write-wins**, which is the right default for scalar
  decisions such as ``answer`` or ``status``.

Only JSON-serialisable values are stored. The checkpointer persists this dict
verbatim, so keeping it free of live objects (gateway handles, retriever,
principals-as-objects) is what makes a thread resumable in a *different process*
after a human approval -- the real requirement behind HITL.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_usage(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Additive reducer for the token/cost channel."""
    base = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "shadow_cost_usd": 0.0,
        "llm_calls": 0,
    }
    for source in (left or {}, right or {}):
        for key, current in list(base.items()):
            base[key] = current + (source.get(key, 0) or 0)
    base["estimated_cost_usd"] = round(float(base["estimated_cost_usd"]), 8)
    base["shadow_cost_usd"] = round(float(base["shadow_cost_usd"]), 8)
    return base


def keep_last(_left: Any, right: Any) -> Any:
    """Explicit last-write-wins reducer (documents intent at the channel)."""
    return right


class AgentState(TypedDict, total=False):
    """Mutable state threaded through every node of the workflow."""

    # --- Request identity (set once by `intake`) ---------------------------
    run_id: str
    thread_id: str
    tenant_id: str
    principal_id: str
    principal_role: str
    principal_groups: list[str]
    principal_scopes: list[str]
    trace_id: str
    request_id: str

    # --- Request parameters -----------------------------------------------
    query: str
    pattern: str
    latency_class: str
    require_free: bool
    max_output_tokens: int | None
    domain_hint: str | None
    allow_actions: bool

    # --- Planner output ---------------------------------------------------
    plan: list[dict[str, Any]]
    intent: str
    domain: str
    risk: str
    requires_action: bool
    action_type: str

    # --- Supervisor loop control ------------------------------------------
    current_step: int
    next_node: str
    iterations: int

    # --- Retrieval --------------------------------------------------------
    retrieval: dict[str, Any]
    citations: list[dict[str, Any]]

    # --- Accumulating channels --------------------------------------------
    findings: Annotated[list[dict[str, Any]], operator.add]
    tool_invocations: Annotated[list[dict[str, Any]], operator.add]
    routing_decisions: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
    usage: Annotated[dict[str, Any], merge_usage]

    # --- Validation -------------------------------------------------------
    validation: dict[str, Any]
    answer: str

    # --- Human-in-the-loop ------------------------------------------------
    proposed_action: dict[str, Any] | None
    approval_id: str | None
    approval_decision: dict[str, Any] | None
    executed_action: dict[str, Any] | None

    # --- Terminal ---------------------------------------------------------
    status: str


def initial_state(
    *,
    run_id: str,
    thread_id: str,
    tenant_id: str,
    principal_id: str,
    principal_role: str,
    principal_groups: list[str],
    principal_scopes: list[str],
    query: str,
    pattern: str,
    latency_class: str,
    require_free: bool,
    max_output_tokens: int | None,
    domain_hint: str | None,
    allow_actions: bool,
    trace_id: str,
    request_id: str,
) -> AgentState:
    """Build a fully-initialised state for a new run."""
    return AgentState(
        run_id=run_id,
        thread_id=thread_id,
        tenant_id=tenant_id,
        principal_id=principal_id,
        principal_role=principal_role,
        principal_groups=list(principal_groups),
        principal_scopes=list(principal_scopes),
        trace_id=trace_id,
        request_id=request_id,
        query=query,
        pattern=pattern,
        latency_class=latency_class,
        require_free=require_free,
        max_output_tokens=max_output_tokens,
        domain_hint=domain_hint,
        allow_actions=allow_actions,
        plan=[],
        intent="",
        domain=domain_hint or "general",
        risk="low",
        requires_action=False,
        action_type="",
        current_step=0,
        next_node="",
        iterations=0,
        retrieval={},
        citations=[],
        findings=[],
        tool_invocations=[],
        routing_decisions=[],
        errors=[],
        usage=merge_usage(None, None),
        validation={},
        answer="",
        proposed_action=None,
        approval_id=None,
        approval_decision=None,
        executed_action=None,
        status="running",
    )


def usage_from_response(response: Any, calls: int = 1) -> dict[str, Any]:
    """Project an :class:`~nexus.schemas.llm.TokenUsage` into the usage channel."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return merge_usage(None, None)
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "estimated_cost_usd": usage.estimated_cost_usd,
        "shadow_cost_usd": usage.shadow_cost_usd,
        "llm_calls": calls,
    }
