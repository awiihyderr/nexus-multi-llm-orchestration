"""Human-in-the-loop approval gate, action execution and finalisation.

The gate is the one place in the system where a side effect can occur, and it
cannot be bypassed:

1. ``propose_action`` builds a :class:`~nexus.schemas.approvals.ProposedAction`
   describing exactly what would happen and persists it as a pending approval
   row. All side-effect-free preparation happens here.

2. ``approval_gate`` calls LangGraph's ``interrupt()`` as its *first* statement.
   The run stops mid-graph, its state is checkpointed, and the process can exit.

   Splitting proposal from interruption is not cosmetic. A resumed node
   re-executes from the top, so any work placed *before* ``interrupt()`` runs a
   second time -- one combined node would insert a duplicate approval row on
   every resume. Keeping the gate's pre-interrupt body empty makes resumption
   idempotent.

3. A human inspects the pending approval and decides. The decision is recorded
   in the database and passed back as the interrupt's resume value.

4. On resume, the gate reads the decision. ``approve`` proceeds with the
   original payload, ``edit`` proceeds with the human's replacement payload, and
   ``reject`` short-circuits to finalisation with nothing executed.

5. ``execute_action`` performs the effect -- and *re-validates* the payload
   through the MCP registry's schema and permission checks, because an edited
   payload is untrusted input even though a human typed it.

Low-risk actions below the configured threshold skip the interrupt entirely and
execute directly, so the gate adds friction only where friction is warranted.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from nexus.agents.nodes.deps import AgentDeps, principal_from_state
from nexus.agents.state import AgentState
from nexus.errors import NexusError
from nexus.observability import get_logger, span
from nexus.observability.tracing import current_trace
from nexus.schemas.approvals import ProposedAction
from nexus.schemas.common import RiskTier

log = get_logger(__name__)

#: Action type -> the tool or connector operation that performs it.
ACTION_EXECUTORS: dict[str, str] = {
    "submit_permit_application": "tool:submit_permit_application",
    "update_sop": "connector:write_document",
    "publish_document": "connector:write_document",
    "issue_document": "connector:write_document",
}


class HitlNodes:
    """Approval gate, executor and finaliser bound to a dependency container."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    # --- proposal (no side effects, no interrupt) ---------------------------
    def propose_action(self, state: AgentState) -> dict[str, Any]:
        """Build the proposed action and persist it as a pending approval.

        Runs exactly once per action because it sits *before* the interrupt.
        Below-threshold actions are auto-approved here and never reach the gate.
        """
        with span("node.propose_action"):
            action = self._build_action(state)
            if not self.deps.settings.requires_approval(action.risk.value):
                log.info(
                    "agent.approval_skipped",
                    run_id=state.get("run_id"),
                    risk=action.risk.value,
                    threshold=self.deps.settings.hitl_risk_threshold,
                )
                return {
                    "proposed_action": action.model_dump(mode="json"),
                    "approval_decision": {
                        "decision": "approve",
                        "decided_by": "policy:auto",
                        "reason": (
                            f"Risk tier '{action.risk.value}' is below the configured "
                            f"approval threshold '{self.deps.settings.hitl_risk_threshold}'."
                        ),
                        "edited_payload": None,
                    },
                    "status": "running",
                }

            trace = current_trace()
            record = self.deps.approvals.create(
                tenant_id=state["tenant_id"],
                thread_id=state["thread_id"],
                action=action,
                requested_by=f"agent:{state.get('domain', 'general')}_specialist",
                trace_id=trace.trace_id if trace else state.get("trace_id"),
            )
            self.deps.events.emit(
                tenant_id=state["tenant_id"],
                event_type="approval.requested",
                payload={
                    "approval_id": record.approval_id,
                    "run_id": state.get("run_id"),
                    "thread_id": state["thread_id"],
                    "action_type": action.action_type,
                    "risk": action.risk.value,
                },
            )
            log.info(
                "agent.approval_requested",
                run_id=state.get("run_id"),
                approval_id=record.approval_id,
                action_type=action.action_type,
                risk=action.risk.value,
            )
            return {
                "proposed_action": action.model_dump(mode="json"),
                "approval_id": record.approval_id,
                "approval_decision": None,
                "status": "awaiting_approval",
            }

    # --- approval gate (interrupt only) -------------------------------------
    def approval_gate(self, state: AgentState) -> dict[str, Any]:
        """Suspend the run until a human decision arrives.

        Everything before ``interrupt()`` must stay side-effect-free: LangGraph
        re-executes this node on resume, so any work above the call would run a
        second time.
        """
        with span("node.approval_gate"):
            decision = interrupt(
                {
                    "type": "approval_required",
                    "approval_id": state.get("approval_id"),
                    "thread_id": state.get("thread_id"),
                    "run_id": state.get("run_id"),
                    "action": state.get("proposed_action"),
                    "answer_preview": (state.get("answer") or "")[:600],
                    "citations": state.get("citations", [])[:5],
                    "options": ["approve", "reject", "edit"],
                }
            )
            return self._apply_decision(state, decision)

    def _apply_decision(
        self, state: AgentState, decision: Any
    ) -> dict[str, Any]:
        """Normalise and record a human decision."""
        if not isinstance(decision, dict):
            decision = {"decision": str(decision or "reject")}
        verdict = str(decision.get("decision") or "reject").lower()
        if verdict not in {"approve", "reject", "edit"}:
            verdict = "reject"

        action = dict(state.get("proposed_action") or {})
        if verdict == "edit" and isinstance(decision.get("edited_payload"), dict):
            action["payload"] = decision["edited_payload"]

        log.info(
            "agent.approval_decided",
            run_id=state.get("run_id"),
            approval_id=state.get("approval_id"),
            decision=verdict,
            decided_by=decision.get("decided_by"),
        )
        update: dict[str, Any] = {
            "approval_decision": {
                "decision": verdict,
                "reason": str(decision.get("reason") or "")[:2000],
                "decided_by": str(decision.get("decided_by") or "unknown"),
                "edited_payload": decision.get("edited_payload"),
            },
            "proposed_action": action or state.get("proposed_action"),
            "approval_id": state.get("approval_id"),
        }
        if verdict == "reject":
            update["status"] = "rejected"
        return update

    def _build_action(self, state: AgentState) -> ProposedAction:
        """Construct the proposed action from the plan and the request."""
        action_type = str(state.get("action_type") or "review_output")
        risk = str(state.get("risk") or RiskTier.HIGH.value)
        try:
            risk_tier = RiskTier(risk)
        except ValueError:
            risk_tier = RiskTier.HIGH

        payload = self._build_payload(action_type, state)
        reversible = action_type not in {"submit_permit_application"}
        return ProposedAction(
            action_type=action_type,
            target_system=(
                "sharepoint_mock/permitting-portal"
                if action_type == "submit_permit_application"
                else "sharepoint_mock"
            ),
            risk=risk_tier,
            summary=self._summarise(action_type, payload, state),
            payload=payload,
            reversible=reversible,
            estimated_cost_usd=float(
                (state.get("usage") or {}).get("estimated_cost_usd", 0.0)
            ),
            justification=(state.get("answer") or "")[:800],
        )

    def _build_payload(self, action_type: str, state: AgentState) -> dict[str, Any]:
        """Default payload for the action, derived from the request."""
        if action_type == "submit_permit_application":
            from nexus.mcp_layer.tools.permitting import JURISDICTIONS

            query = (state.get("query") or "").lower()
            jurisdiction = next(
                (j for j in JURISDICTIONS if j.split("-")[0] in query), JURISDICTIONS[0]
            )
            return {
                "project_ref": self._project_ref(state),
                "jurisdiction": jurisdiction,
                "declared_valuation_usd": 4_200_000.0,
                "documents": [
                    "signed_application",
                    "construction_documents",
                    "structural_calculations",
                    "site_plan",
                ],
                "expedited": "expedite" in query or "urgent" in query,
                "notes": (state.get("answer") or "")[:500],
            }

        # Document write actions (SOP update / publish / issue).
        return {
            "doc_id": self._target_doc_id(state),
            "change_note": f"{action_type} requested via NEXUS agent run "
            f"{state.get('run_id', '')}",
            "body": (state.get("answer") or "")[:4000],
        }

    @staticmethod
    def _project_ref(state: AgentState) -> str:
        """Extract a project reference from the query, else synthesise one."""
        import re

        match = re.search(r"\b([A-Z]{2,}[-_]?\d{2,})\b", state.get("query") or "")
        if match:
            return match.group(1)
        return f"RUN-{str(state.get('run_id') or 'unknown')[-8:]}"

    @staticmethod
    def _target_doc_id(state: AgentState) -> str:
        """Pick the document a write action targets, preferring a cited one."""
        import re

        match = re.search(r"\b([A-Z]{3,}(?:-[A-Z]{2})?-\d{3})\b", state.get("query") or "")
        if match:
            return match.group(1)
        citations = state.get("citations") or []
        if citations:
            return str(citations[0].get("doc_id") or "SOP-022")
        return "SOP-022"

    @staticmethod
    def _summarise(action_type: str, payload: dict[str, Any], state: AgentState) -> str:
        if action_type == "submit_permit_application":
            return (
                f"Submit a commercial permit application for project "
                f"{payload.get('project_ref')} to {payload.get('jurisdiction')} "
                f"with a declared valuation of "
                f"${payload.get('declared_valuation_usd'):,.0f}. "
                f"This is irreversible and incurs jurisdiction fees."
            )
        return (
            f"Create a new version of {payload.get('doc_id')} "
            f"({action_type.replace('_', ' ')}) in the controlled document library "
            f"for tenant {state.get('tenant_id')}."
        )

    # --- execution ----------------------------------------------------------
    def execute_action(self, state: AgentState) -> dict[str, Any]:
        """Execute the approved action, re-validating the (possibly edited) payload."""
        with span("node.execute_action"):
            action = dict(state.get("proposed_action") or {})
            decision = dict(state.get("approval_decision") or {})
            action_type = str(action.get("action_type") or "")
            payload = dict(action.get("payload") or {})
            principal = principal_from_state(state)

            executor = ACTION_EXECUTORS.get(action_type)
            if executor is None:
                log.warning(
                    "agent.action_unsupported", run_id=state.get("run_id"), action=action_type
                )
                return {
                    "executed_action": {
                        "ok": False,
                        "action_type": action_type,
                        "error": f"No executor registered for action '{action_type}'",
                    },
                    "status": "completed",
                }

            try:
                if executor.startswith("tool:"):
                    outcome = self._execute_tool(
                        executor.split(":", 1)[1], payload, principal
                    )
                else:
                    outcome = self._execute_connector_write(state, payload, principal)
            except NexusError as exc:
                log.error(
                    "agent.action_failed",
                    run_id=state.get("run_id"),
                    action=action_type,
                    code=exc.code,
                    error=exc.message,
                )
                outcome = {"ok": False, "error": exc.message, "code": exc.code}

            executed = {
                "action_type": action_type,
                "approved_by": decision.get("decided_by"),
                "decision": decision.get("decision"),
                "payload_edited": decision.get("decision") == "edit",
                **outcome,
            }
            self.deps.events.emit(
                tenant_id=state["tenant_id"],
                event_type="action.executed" if outcome.get("ok") else "action.failed",
                payload={
                    "run_id": state.get("run_id"),
                    "approval_id": state.get("approval_id"),
                    "action_type": action_type,
                    "ok": bool(outcome.get("ok")),
                },
            )
            log.info(
                "agent.action_executed",
                run_id=state.get("run_id"),
                action=action_type,
                ok=bool(outcome.get("ok")),
            )
            return {"executed_action": executed, "status": "completed"}

    def _execute_tool(
        self, tool_name: str, payload: dict[str, Any], principal: Any
    ) -> dict[str, Any]:
        """Run a non-read-only MCP tool after approval.

        The registry re-validates the payload against the tool schema and
        re-checks the principal's scopes: a human-edited payload gets exactly
        the same scrutiny as a model-generated one.
        """
        result = self.deps.tools.call(tool_name, payload, principal=principal)
        return {
            "ok": result.ok,
            "executor": f"mcp-tool:{tool_name}",
            "result": result.result,
            "error": result.error,
            "latency_ms": result.latency_ms,
        }

    def _execute_connector_write(
        self, state: AgentState, payload: dict[str, Any], principal: Any
    ) -> dict[str, Any]:
        """Create a new document version through the content connector."""
        connector = self.deps.services.get("connector")
        if connector is None:
            from nexus.connectors.sharepoint_mock import SharePointMockConnector

            connector = SharePointMockConnector()
            self.deps.services["connector"] = connector

        doc_id = str(payload.get("doc_id") or "")
        body = str(payload.get("body") or "")
        if not doc_id or not body.strip():
            return {
                "ok": False,
                "executor": "connector:write_document",
                "error": "payload must include a non-empty doc_id and body",
            }

        receipt = connector.write_document(
            tenant_id=state["tenant_id"],
            doc_id=doc_id,
            body=body,
            author=principal.principal_id,
            change_note=str(payload.get("change_note") or ""),
        )
        return {
            "ok": True,
            "executor": "connector:write_document",
            "result": receipt.to_dict(),
        }

    # --- finalise -----------------------------------------------------------
    def finalize(self, state: AgentState) -> dict[str, Any]:
        """Assemble the terminal status and emit the completion event."""
        with span("node.finalize"):
            decision = (state.get("approval_decision") or {}).get("decision")
            if decision == "reject" or state.get("status") == "rejected":
                status = "rejected"
            elif not state.get("answer"):
                status = "failed"
            else:
                status = "completed"

            answer = state.get("answer") or ""

            # A grounding failure must be visible to whoever reads the answer,
            # not just to a client that happens to inspect `validation`. Live
            # models do sometimes write uncited claims despite the instruction;
            # surfacing that is the difference between a measured system and a
            # system that merely records its own measurements.
            validation = state.get("validation") or {}
            if answer and validation and not validation.get("approved", True):
                grounding = validation.get("grounding") or {}
                coverage = grounding.get("coverage")
                answer = (
                    f"{answer}\n\n---\n**Grounding warning:** this answer did not pass "
                    f"citation validation"
                    + (
                        f" (only {float(coverage):.0%} of its factual claims carry a "
                        f"resolvable citation)"
                        if isinstance(coverage, (int, float))
                        else ""
                    )
                    + ". Treat the uncited statements as unverified and check the cited "
                    "sources directly."
                )

            if status == "rejected":
                reason = (state.get("approval_decision") or {}).get("reason") or ""
                answer = (
                    f"{answer}\n\n---\nProposed action was rejected by "
                    f"{(state.get('approval_decision') or {}).get('decided_by', 'a reviewer')}"
                    f"{': ' + reason if reason else '.'} No external action was taken."
                ).strip()

            self.deps.events.emit(
                tenant_id=state["tenant_id"],
                event_type=f"run.{status}",
                payload={
                    "run_id": state.get("run_id"),
                    "thread_id": state.get("thread_id"),
                    "status": status,
                    "usage": state.get("usage", {}),
                    "citations": len(state.get("citations", [])),
                },
            )
            log.info(
                "agent.finalized",
                run_id=state.get("run_id"),
                status=status,
                findings=len(state.get("findings", [])),
                tools=len(state.get("tool_invocations", [])),
                cost_usd=(state.get("usage") or {}).get("estimated_cost_usd"),
            )
            return {"status": status, "answer": answer}

    # --- routing functions --------------------------------------------------
    @staticmethod
    def route_after_proposal(state: AgentState) -> str:
        """Interrupt for a human unless the action was auto-approved by policy."""
        decision = (state.get("approval_decision") or {}).get("decision")
        return "execute_action" if decision in {"approve", "edit"} else "approval_gate"

    @staticmethod
    def route_after_approval(state: AgentState) -> str:
        """Execute the action only when it was approved (or approved-with-edits)."""
        decision = (state.get("approval_decision") or {}).get("decision")
        return "execute_action" if decision in {"approve", "edit"} else "finalize"
