"""Intake, Planner and Routing Supervisor nodes.

The **Planner** turns a natural-language request into a typed plan: an intent, a
domain, a risk tier, whether a side-effecting action is implied, and an ordered
list of steps each assigned to a domain specialist. It is a *cheap* LLM call --
routed as a ``CLASSIFICATION`` task in JSON mode -- because planning quality is
dominated by prompt structure, not model size.

The **Supervisor** is deliberately *not* an LLM call. It is a deterministic
dispatcher over the plan: it picks the next step, decides whether that step
needs retrieval or tools, enforces the iteration ceiling, and decides when the
run moves to approval or finalisation. Making routing deterministic means the
control flow is testable, free, and cannot hallucinate a nonexistent agent --
which is the failure mode of supervisor-as-LLM designs.
"""

from __future__ import annotations

import json
import re
from typing import Any

from nexus.agents.nodes.deps import (
    MAX_ITERATIONS,
    AgentDeps,
    current_plan_step,
)
from nexus.agents.state import AgentState, usage_from_response
from nexus.observability import get_logger, span
from nexus.prompting import PLANNER_SYSTEM, render_request
from nexus.schemas.common import AgentRole, RiskTier, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest

log = get_logger(__name__)

#: Imperative phrasings that imply an external side effect, mapped to the action
#: that would perform it. First match wins.
#:
#: This exists because the human-approval gate is a **safety control**, and a
#: safety control must not be defeasible by a model failing to notice. During
#: live verification a free-tier planner read "Submit the permit application for
#: project TOWER-12" and returned ``requires_action: false``, which would have
#: skipped the gate entirely. Model judgement may now only *escalate* -- the
#: deterministic detector below can add an action, never remove one.
SIDE_EFFECT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(submit|file|lodge|send|apply\s+for)\b[^.]{0,60}?"
            r"\b(permit|application|submittal)\b",
            re.IGNORECASE,
        ),
        "submit_permit_application",
    ),
    (
        re.compile(
            r"\b(update|revise|amend|modify|change|rewrite)\b[^.]{0,60}?"
            r"\b(sop|procedure|standard\s+operating)\b",
            re.IGNORECASE,
        ),
        "update_sop",
    ),
    (
        re.compile(
            r"\b(publish|release|distribute)\b[^.]{0,60}?"
            r"\b(document|drawing|package|revision|standard)\b",
            re.IGNORECASE,
        ),
        "publish_document",
    ),
    (
        re.compile(
            r"\b(issue)\b[^.]{0,60}?\b(document|drawing|package|revision|for\s+construction)\b",
            re.IGNORECASE,
        ),
        "issue_document",
    ),
)


def detect_side_effect(query: str) -> str | None:
    """Deterministically detect a requested external side effect.

    Returns the action type implied by the request, or ``None``. Pure, free and
    auditable -- which is what a gate on irreversible actions needs to be.
    """
    if not query:
        return None
    for pattern, action_type in SIDE_EFFECT_PATTERNS:
        if pattern.search(query):
            return action_type
    return None


VALID_AGENTS = {role.value for role in AgentRole}
VALID_SPECIALISTS = {
    AgentRole.ARCHITECTURE.value,
    AgentRole.ENGINEERING.value,
    AgentRole.PERMITTING.value,
    AgentRole.SOP.value,
}
VALID_RISKS = {tier.value for tier in RiskTier}
DOMAIN_TO_SPECIALIST = {
    "architecture": AgentRole.ARCHITECTURE.value,
    "engineering": AgentRole.ENGINEERING.value,
    "permitting": AgentRole.PERMITTING.value,
    "sop": AgentRole.SOP.value,
    "general": AgentRole.ENGINEERING.value,
}


def repair_truncated_json(fragment: str) -> dict[str, Any]:
    """Salvage the complete prefix of a truncated JSON object.

    A reasoning model that exhausts its completion budget mid-object leaves
    valid JSON that simply stops, e.g.::

        {"intent": "submit_permit", "risk": "high", "steps": [{"description": "Retri

    Discarding that outright loses the fields that matter most -- intent, domain,
    risk, ``requires_action`` -- which all appear before the cut. This walks the
    fragment tracking string state and bracket depth, rewinds to the last
    completed key/value pair, and closes the structure.

    Returns the salvaged object, or ``{}`` if nothing coherent can be recovered.
    """
    stack: list[str] = []
    in_string = False
    escaped = False
    # Index just past the last point where a value finished at the top level of
    # some container -- a safe place to cut.
    last_safe = -1

    for index, char in enumerate(fragment):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if stack:
                stack.pop()
            last_safe = index + 1
        elif char == ",":
            last_safe = index  # cut *before* the comma

    if last_safe <= 0:
        return {}

    head = fragment[:last_safe].rstrip().rstrip(",")
    # Re-derive the closers needed for the truncated prefix.
    stack = []
    in_string = False
    escaped = False
    for char in head:
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]" and stack:
            stack.pop()

    candidate = head + ("" if not in_string else '"') + "".join(reversed(stack))
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object out of a model response.

    Handles the three ways real models deviate from "respond with JSON only":
    fencing it in a code block, wrapping it in prose, and running out of
    completion budget mid-object. The last case is common on reasoning models
    and is repaired rather than discarded (see :func:`repair_truncated_json`).

    A planner that cannot be parsed must degrade to a default plan, never crash
    the run -- the caller still deserves a grounded answer.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:]

    start = stripped.find("{")
    if start == -1:
        return {}

    end = stripped.rfind("}")
    if end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass  # fall through to repair

    salvaged = repair_truncated_json(stripped[start:])
    if salvaged:
        log.warning(
            "agent.json_repaired",
            recovered_keys=sorted(salvaged),
            fragment_chars=len(stripped) - start,
        )
    return salvaged


class PlanningNodes:
    """Intake / Planner / Supervisor bound to a dependency container."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    # --- intake -------------------------------------------------------------
    def intake(self, state: AgentState) -> dict[str, Any]:
        """Validate and normalise the inbound request."""
        with span("node.intake"):
            query = (state.get("query") or "").strip()
            log.info(
                "agent.intake",
                run_id=state.get("run_id"),
                tenant_id=state.get("tenant_id"),
                pattern=state.get("pattern"),
                query_chars=len(query),
            )
            return {"query": query, "status": "running", "iterations": 0}

    # --- planner ------------------------------------------------------------
    def planner(self, state: AgentState) -> dict[str, Any]:
        """Decompose the request into a typed, agent-assigned plan."""
        with span("node.planner"):
            request = LLMRequest(
                messages=[
                    ChatMessage(role="system", content=PLANNER_SYSTEM),
                    ChatMessage(
                        role="user",
                        content=self._planner_user_prompt(state),
                    ),
                ],
                # Planning is a structured-classification task: cheap and fast.
                task_type=TaskType.CLASSIFICATION,
                json_mode=True,
                require_free=bool(state.get("require_free")),
                max_output_tokens=state.get("max_output_tokens"),
                purpose="planner",
            )
            response = self.deps.gateway.complete(
                request,
                tenant_id=state["tenant_id"],
                principal_id=state.get("principal_id"),
                run_id=state.get("run_id"),
            )
            parsed = extract_json(response.content)
            plan, meta = self._normalise_plan(parsed, state)

            log.info(
                "agent.planned",
                run_id=state.get("run_id"),
                intent=meta["intent"],
                domain=meta["domain"],
                risk=meta["risk"],
                requires_action=meta["requires_action"],
                steps=len(plan),
                model=response.model_used,
            )
            return {
                "plan": plan,
                **meta,
                "current_step": 0,
                "routing_decisions": [
                    {"node": "planner", **response.routing.model_dump(mode="json")}
                ],
                "usage": usage_from_response(response),
            }

    @staticmethod
    def _planner_user_prompt(state: AgentState) -> str:
        parts = [render_request(state.get("query", ""))]
        if state.get("domain_hint"):
            parts.append(f"Caller domain hint: {state['domain_hint']}")
        parts.append(f"Caller role: {state.get('principal_role', 'unknown')}")
        if not state.get("allow_actions", True):
            parts.append(
                "The caller has disabled side-effecting actions for this run: set "
                "requires_action to false regardless of the request."
            )
        parts.append(
            "Available MCP tools: lookup_building_code, search_project_knowledge, "
            "list_available_documents, estimate_cost_schedule, "
            "submit_permit_application (high risk)."
        )
        return "\n".join(parts)

    def _normalise_plan(
        self, parsed: dict[str, Any], state: AgentState
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Coerce a model-produced plan into a valid, bounded internal plan.

        Everything is validated against closed vocabularies: an unknown agent
        name, task type or risk tier is replaced with a safe default rather than
        trusted. The plan is also truncated, so a model cannot cause unbounded
        work by emitting fifty steps.
        """
        domain = str(parsed.get("domain") or state.get("domain_hint") or "general").lower()
        if domain not in DOMAIN_TO_SPECIALIST:
            domain = "general"

        allow_actions = bool(state.get("allow_actions", True))
        model_flagged = bool(parsed.get("requires_action"))
        detected = detect_side_effect(state.get("query", ""))

        # Either signal is enough to require approval; neither can waive it.
        requires_action = allow_actions and (model_flagged or detected is not None)
        if detected is not None and not model_flagged:
            log.warning(
                "agent.side_effect_escalated",
                run_id=state.get("run_id"),
                detected_action=detected,
                reason="planner did not flag an action the request plainly implies",
            )
        # Prefer the deterministic classification: it is auditable and cannot
        # invent an action type the executor does not implement.
        action_type = (
            (detected or str(parsed.get("action_type") or "")) if requires_action else ""
        )

        risk = str(parsed.get("risk") or "").lower()
        if risk not in VALID_RISKS:
            risk = RiskTier.HIGH.value if requires_action else RiskTier.LOW.value
        if requires_action and risk in {RiskTier.LOW.value, RiskTier.MEDIUM.value}:
            # A side-effecting action is never low risk, whatever the model said.
            risk = RiskTier.HIGH.value

        known_tools = set(self.deps.tools.tool_names())
        raw_steps = parsed.get("steps")
        steps: list[dict[str, Any]] = []
        if isinstance(raw_steps, list):
            for index, raw in enumerate(raw_steps[:4]):
                if not isinstance(raw, dict):
                    continue
                agent = str(raw.get("assigned_agent") or "").strip()
                if agent not in VALID_SPECIALISTS:
                    agent = DOMAIN_TO_SPECIALIST[domain]
                task_type = str(raw.get("task_type") or "").strip().lower()
                if task_type not in {t.value for t in TaskType}:
                    task_type = TaskType.REASONING.value
                tool_calls = [
                    str(t)
                    for t in (raw.get("tool_calls") or [])
                    if str(t) in known_tools
                ]
                steps.append(
                    {
                        "step_id": f"s{index + 1}",
                        "description": str(
                            raw.get("description") or "Analyse the request."
                        )[:500],
                        "assigned_agent": agent,
                        "task_type": task_type,
                        "requires_retrieval": bool(raw.get("requires_retrieval", True)),
                        "tool_calls": tool_calls,
                    }
                )

        if not steps:
            # Degraded but still useful: one grounded analysis step.
            steps = [
                {
                    "step_id": "s1",
                    "description": "Retrieve the governing documents and answer the request.",
                    "assigned_agent": DOMAIN_TO_SPECIALIST[domain],
                    "task_type": TaskType.REASONING.value,
                    "requires_retrieval": True,
                    "tool_calls": [],
                }
            ]

        meta = {
            "intent": str(parsed.get("intent") or "analyse_and_respond")[:120],
            "domain": domain,
            "risk": risk,
            "requires_action": requires_action,
            "action_type": action_type,
        }
        return steps, meta

    # --- supervisor ---------------------------------------------------------
    def supervisor(self, state: AgentState) -> dict[str, Any]:
        """Deterministically choose the next node.

        Decision order:

        1. iteration ceiling reached -> validate what we have;
        2. no step left -> approval gate if an action is pending, else validate;
        3. step needs retrieval -> retrieve;
        4. step needs tools -> tools;
        5. otherwise -> specialist.
        """
        with span("node.supervisor"):
            iterations = int(state.get("iterations", 0)) + 1
            step = current_plan_step(state)

            if iterations > MAX_ITERATIONS:
                log.warning(
                    "agent.iteration_ceiling",
                    run_id=state.get("run_id"),
                    iterations=iterations,
                )
                return {
                    "iterations": iterations,
                    "next_node": "validator",
                    "errors": [
                        f"Supervisor iteration ceiling ({MAX_ITERATIONS}) reached; "
                        f"finalising with the findings gathered so far."
                    ],
                }

            if step is None:
                next_node = "validator"
            elif step.get("requires_retrieval", True) and not state.get("retrieval"):
                next_node = "retrieve"
            elif step.get("tool_calls") and not self._tools_done(state, step):
                next_node = "tools"
            else:
                next_node = "specialist"

            log.debug(
                "agent.supervisor",
                run_id=state.get("run_id"),
                iteration=iterations,
                step=(step or {}).get("step_id"),
                agent=(step or {}).get("assigned_agent"),
                next_node=next_node,
            )
            return {"iterations": iterations, "next_node": next_node}

    @staticmethod
    def _tools_done(state: AgentState, step: dict[str, Any]) -> bool:
        """Whether every tool this step asked for has already been invoked."""
        invoked = {inv.get("tool_name") for inv in state.get("tool_invocations", [])}
        return all(tool in invoked for tool in step.get("tool_calls", []))

    # --- routing function ---------------------------------------------------
    @staticmethod
    def route_from_supervisor(state: AgentState) -> str:
        """Conditional-edge mapper reading the supervisor's decision."""
        return state.get("next_node") or "validator"
