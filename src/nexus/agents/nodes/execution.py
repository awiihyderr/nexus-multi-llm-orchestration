"""Tool-execution and domain-specialist nodes.

``tools``
    Invokes the read-only MCP tools the active plan step requested. Tools that
    are *not* read-only are never executed here -- they are deferred to the
    approval gate, which is the single enforcement point for side effects.

``specialist``
    Runs the assigned domain specialist over the retrieved evidence using the
    caller's chosen execution pattern (independent / parallel / sequential /
    collaborative). The grounded answer, its citations and the agreement score
    are recorded as a finding, and the specialist advances the plan cursor.
"""

from __future__ import annotations

from typing import Any

from nexus.agents.nodes.deps import AgentDeps, current_plan_step, principal_from_state
from nexus.agents.state import AgentState
from nexus.errors import NexusError
from nexus.observability import get_logger, span
from nexus.prompting import build_specialist_prompt, specialist_system
from nexus.rag.grounding import used_citations
from nexus.schemas.common import ExecutionPattern, LatencyClass, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest
from nexus.schemas.rag import Citation

log = get_logger(__name__)

#: Tool arguments the agent can infer without asking the model, keyed by tool.
#: Keeping this table explicit avoids a second LLM call purely to fill in
#: obvious parameters, and makes tool-argument behaviour unit-testable.
_TOPIC_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("setback", "side yard", "front yard", "rear yard"), "setbacks"),
    (("height", "storey", "stories", "tall"), "height"),
    (("submittal", "submit", "documents required", "application"), "submittal"),
    (("timeline", "how long", "review time", "turnaround", "days"), "review_timeline"),
    (("inspection", "inspect"), "inspections"),
    (("compatibility", "residential adjacency"), "compatibility"),
]


class ExecutionNodes:
    """Tool and specialist nodes bound to a dependency container."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    # --- tools --------------------------------------------------------------
    def tools(self, state: AgentState) -> dict[str, Any]:
        """Invoke the read-only tools requested by the current plan step."""
        with span("node.tools"):
            principal = principal_from_state(state)
            step = current_plan_step(state) or {}
            requested = list(step.get("tool_calls") or [])
            already = {inv.get("tool_name") for inv in state.get("tool_invocations", [])}

            invocations: list[dict[str, Any]] = []
            errors: list[str] = []

            for tool_name in requested:
                if tool_name in already:
                    continue
                try:
                    definition = self.deps.tools.registry.get(tool_name)
                except NexusError as exc:
                    errors.append(f"tool '{tool_name}': {exc.message}")
                    continue

                if not definition.read_only:
                    # Side effects only ever happen behind the approval gate.
                    log.info(
                        "agent.tool_deferred",
                        run_id=state.get("run_id"),
                        tool=tool_name,
                        risk=definition.risk.value,
                    )
                    continue

                arguments = self._infer_arguments(tool_name, state)
                try:
                    result = self.deps.tools.call(
                        tool_name, arguments, principal=principal
                    )
                except NexusError as exc:
                    log.warning(
                        "agent.tool_rejected",
                        run_id=state.get("run_id"),
                        tool=tool_name,
                        code=exc.code,
                    )
                    invocations.append(
                        {
                            "tool_name": tool_name,
                            "arguments": arguments,
                            "ok": False,
                            "result": None,
                            "error": exc.message,
                            "latency_ms": 0.0,
                            "transport": self.deps.tools.transport,
                        }
                    )
                    errors.append(f"tool '{tool_name}' rejected: {exc.message}")
                    continue

                invocations.append(
                    {
                        "tool_name": result.tool_name,
                        "arguments": arguments,
                        "ok": result.ok,
                        "result": result.result,
                        "error": result.error,
                        "latency_ms": result.latency_ms,
                        "transport": self.deps.tools.transport,
                    }
                )

            log.info(
                "agent.tools_done",
                run_id=state.get("run_id"),
                requested=len(requested),
                executed=len(invocations),
            )
            update: dict[str, Any] = {"tool_invocations": invocations}
            if errors:
                update["errors"] = errors
            return update

    def _infer_arguments(self, tool_name: str, state: AgentState) -> dict[str, Any]:
        """Derive tool arguments from the request without an extra LLM call."""
        query = (state.get("query") or "").lower()

        if tool_name == "lookup_building_code":
            from nexus.mcp_layer.tools.permitting import (
                available_topics,
                resolve_jurisdiction,
            )

            jurisdiction = resolve_jurisdiction(query)
            topics = available_topics(jurisdiction)
            # Only propose a (jurisdiction, topic) pair the code table actually
            # holds. Inferring a plausible-but-absent combination would produce a
            # guaranteed tool failure and a worse answer.
            topic = next(
                (
                    candidate
                    for keywords, candidate in _TOPIC_KEYWORDS
                    if candidate in topics and any(k in query for k in keywords)
                ),
                topics[0] if topics else "submittal",
            )
            return {"jurisdiction": jurisdiction, "topic": topic}

        if tool_name == "search_project_knowledge":
            return {"query": state.get("query", "")[:1000], "top_k": 5}

        if tool_name == "list_available_documents":
            domain = state.get("domain") or "general"
            return {"domain": domain} if domain != "general" else {}

        if tool_name == "estimate_cost_schedule":
            # Without explicit quantities the agent estimates the professional
            # services scope implied by the request, and the tool's assumptions
            # list makes that substitution visible in the answer.
            items = [{"item": "permit_package_preparation", "quantity": 1}]
            if "review" in query or "peer review" in query:
                items.append({"item": "lateral_system_peer_review", "quantity": 1})
            return {"scope_items": items, "design_stage": "schematic"}

        return {}

    # --- specialist ---------------------------------------------------------
    def specialist(self, state: AgentState) -> dict[str, Any]:
        """Run the assigned domain specialist over the retrieved evidence."""
        with span("node.specialist"):
            step = current_plan_step(state) or {}
            agent_role = str(step.get("assigned_agent") or "engineering_specialist")
            citations = [Citation.model_validate(c) for c in state.get("citations", [])]

            # Carry each citation's run-stable marker into the prompt, so a
            # marker the specialist writes means the same document for the whole
            # run rather than being renumbered per step.
            context_entries = [
                {
                    "marker": c.marker,
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "version": c.version,
                    "text": c.excerpt,
                }
                for c in citations
            ]
            tool_context = self._render_tool_context(state)
            question = state.get("query", "")
            if tool_context:
                question = f"{question}\n\nTool results available:\n{tool_context}"

            request = LLMRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=specialist_system(agent_role, state.get("domain", "general")),
                    ),
                    ChatMessage(
                        role="user",
                        content=build_specialist_prompt(
                            question=question,
                            context_entries=context_entries,
                            step_description=str(step.get("description") or ""),
                        ),
                    ),
                ],
                task_type=self._task_type(step),
                latency_class=self._latency_class(state),
                require_free=bool(state.get("require_free")),
                max_output_tokens=state.get("max_output_tokens"),
                purpose=f"specialist:{agent_role}",
            )

            pattern = self._pattern(state)
            result = self.deps.orchestrator.execute(
                request,
                pattern=pattern,
                tenant_id=state["tenant_id"],
                principal_id=state.get("principal_id"),
                run_id=state.get("run_id"),
                fanout=3 if pattern is ExecutionPattern.COLLABORATIVE else 2,
            )
            content = result.consensus or (
                result.responses[-1].content if result.responses else ""
            )

            finding = {
                "agent": agent_role,
                "step_id": str(step.get("step_id") or "s1"),
                "content": content,
                "citations": [c.model_dump(mode="json") for c in used_citations(content, citations)],
                "model_used": result.responses[-1].model_used if result.responses else "",
                "confidence": float(result.agreement_score or 0.0),
                "pattern": result.pattern,
                "models_consulted": [r.model_used for r in result.responses],
                "agreement_score": result.agreement_score,
                "validator_verdict": result.validator_verdict,
            }

            log.info(
                "agent.specialist_done",
                run_id=state.get("run_id"),
                agent=agent_role,
                pattern=result.pattern,
                models=len(result.responses),
                agreement=result.agreement_score,
                answer_chars=len(content),
            )

            usage = {
                "prompt_tokens": result.aggregate_usage.prompt_tokens,
                "completion_tokens": result.aggregate_usage.completion_tokens,
                "total_tokens": result.aggregate_usage.total_tokens,
                "estimated_cost_usd": result.aggregate_usage.estimated_cost_usd,
                "shadow_cost_usd": result.aggregate_usage.shadow_cost_usd,
                "llm_calls": len(result.responses),
            }
            return {
                "findings": [finding],
                "answer": content,
                "current_step": int(state.get("current_step", 0)) + 1,
                # Clear retrieval so the next step retrieves for its own focus.
                "retrieval": {},
                "routing_decisions": [
                    {"node": f"specialist:{agent_role}", **r.routing.model_dump(mode="json")}
                    for r in result.responses
                ],
                "usage": usage,
            }

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _render_tool_context(state: AgentState) -> str:
        """Summarise successful tool results for the specialist prompt."""
        lines: list[str] = []
        for invocation in state.get("tool_invocations", []):
            if not invocation.get("ok"):
                continue
            payload = invocation.get("result") or {}
            name = invocation.get("tool_name")
            if name == "lookup_building_code":
                citation = payload.get("citation") or {}
                lines.append(
                    f"- {name}: {payload.get('requirement', '')} "
                    f"(code ref {payload.get('code_reference', '')}; "
                    f"source {citation.get('doc_id', '')} "
                    f"{citation.get('section', '')} {citation.get('version', '')})"
                )
            elif name == "estimate_cost_schedule":
                lines.append(
                    f"- {name}: total ${payload.get('total_cost_usd')} over "
                    f"{payload.get('estimated_duration_weeks')} weeks "
                    f"(confidence {payload.get('confidence')}; "
                    f"contingency {payload.get('contingency_rate')})"
                )
            elif name == "search_project_knowledge":
                docs = ", ".join(
                    f"{r.get('doc_id')} {r.get('section', '')}"
                    for r in (payload.get("results") or [])[:3]
                )
                lines.append(f"- {name}: matched {docs}")
            else:
                lines.append(f"- {name}: {str(payload)[:220]}")
        return "\n".join(lines)

    @staticmethod
    def _task_type(step: dict[str, Any]) -> TaskType:
        raw = str(step.get("task_type") or TaskType.REASONING.value)
        try:
            return TaskType(raw)
        except ValueError:
            return TaskType.REASONING

    @staticmethod
    def _latency_class(state: AgentState) -> LatencyClass:
        try:
            return LatencyClass(str(state.get("latency_class") or LatencyClass.STANDARD.value))
        except ValueError:
            return LatencyClass.STANDARD

    @staticmethod
    def _pattern(state: AgentState) -> ExecutionPattern:
        try:
            return ExecutionPattern(str(state.get("pattern") or ExecutionPattern.INDEPENDENT.value))
        except ValueError:
            return ExecutionPattern.INDEPENDENT
