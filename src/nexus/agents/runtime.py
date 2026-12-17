"""Agent runtime: the façade the API and CLI call.

Responsibilities:

* start a run (new thread, or continue an existing one);
* detect an ``approval_gate`` interrupt and surface the pending approval instead
  of pretending the run finished;
* resume an interrupted thread with a human decision;
* project raw graph state into the typed :class:`AgentRunResponse` contract;
* record every run and its cost in the ledger-backed stores.

The runtime is synchronous. LangGraph nodes here are sync, and FastAPI runs sync
endpoints in a worker thread, so adding an async layer would buy nothing and
would complicate the SQLite checkpointer's threading story.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from nexus.agents.graph import WORKFLOW_NAME, CompiledWorkflow, get_workflow
from nexus.agents.nodes.deps import AgentDeps
from nexus.agents.state import initial_state
from nexus.errors import (
    ApprovalNotFoundError,
    InvalidApprovalStateError,
    NexusError,
)
from nexus.observability import get_logger, span
from nexus.observability.tracing import TraceContext, current_trace, new_trace, trace_scope
from nexus.persistence.repositories import ApprovalRepository, RunRepository
from nexus.schemas.agent import (
    AgentRunRequest,
    AgentRunResponse,
    AgentStepTrace,
    PlanStep,
    SpecialistFinding,
    ToolInvocation,
    ValidationReport,
)
from nexus.schemas.approvals import ApprovalDecisionRequest, ApprovalRecord, ApprovalStatus
from nexus.schemas.common import RiskTier
from nexus.schemas.llm import RoutingDecision, TokenUsage
from nexus.schemas.rag import Citation, GroundingReport
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

#: Guard against a pathological plan looping forever inside one invocation.
RECURSION_LIMIT = 60


class AgentRuntime:
    """Starts, inspects and resumes stateful multi-agent runs."""

    def __init__(
        self,
        *,
        workflow: CompiledWorkflow | None = None,
        deps: AgentDeps | None = None,
    ) -> None:
        self.workflow = workflow or get_workflow(deps)
        self.deps = self.workflow.deps
        self.runs = RunRepository(self.deps.db)
        self.approvals = ApprovalRepository(self.deps.db)

    # --- Start --------------------------------------------------------------
    def run(
        self, request: AgentRunRequest, *, principal: Principal
    ) -> AgentRunResponse:
        """Execute the workflow for ``request`` under ``principal``."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        thread_id = request.thread_id or f"thr_{uuid.uuid4().hex[:12]}"
        trace = current_trace() or new_trace(
            tenant_id=principal.tenant_id, user_id=principal.principal_id
        )

        state = initial_state(
            run_id=run_id,
            thread_id=thread_id,
            tenant_id=principal.tenant_id,
            principal_id=principal.principal_id,
            principal_role=principal.role,
            principal_groups=list(principal.groups),
            principal_scopes=list(principal.scopes),
            query=request.query,
            pattern=request.pattern.value,
            latency_class=request.latency_class.value,
            require_free=request.require_free_models,
            max_output_tokens=request.max_output_tokens,
            domain_hint=request.domain_hint,
            allow_actions=request.allow_actions,
            trace_id=trace.trace_id,
            request_id=trace.request_id,
        )

        self.runs.create(
            run_id=run_id,
            tenant_id=principal.tenant_id,
            thread_id=thread_id,
            query=request.query,
            trace_id=trace.trace_id,
        )
        return self._invoke(state, thread_id=thread_id, run_id=run_id, trace=trace)

    # --- Resume -------------------------------------------------------------
    def resume(
        self,
        *,
        approval_id: str,
        decision: ApprovalDecisionRequest,
        principal: Principal,
    ) -> AgentRunResponse:
        """Record a human decision and resume the interrupted thread.

        The approval row is updated *before* the graph resumes, so the audit
        trail exists even if resumption subsequently fails.
        """
        from langgraph.types import Command

        record = self.approvals.get(approval_id, principal.tenant_id)
        if record.status is not ApprovalStatus.PENDING:
            raise InvalidApprovalStateError(
                f"Approval '{approval_id}' is already {record.status.value}",
                approval_id=approval_id,
                status=record.status.value,
            )
        if decision.decision == "edit" and not decision.edited_payload:
            raise InvalidApprovalStateError(
                "An 'edit' decision requires an edited_payload",
                approval_id=approval_id,
            )

        status_map = {
            "approve": ApprovalStatus.APPROVED,
            "reject": ApprovalStatus.REJECTED,
            "edit": ApprovalStatus.EDITED,
        }
        decided_by = decision.decided_by or principal.principal_id
        self.approvals.decide(
            approval_id=approval_id,
            tenant_id=principal.tenant_id,
            status=status_map[decision.decision],
            decided_by=decided_by,
            reason=decision.reason,
            edited_payload=decision.edited_payload,
        )

        trace = current_trace() or new_trace(
            tenant_id=principal.tenant_id, user_id=principal.principal_id
        )
        resume_value = {
            "decision": decision.decision,
            "reason": decision.reason,
            "decided_by": decided_by,
            "edited_payload": decision.edited_payload,
        }
        log.info(
            "agent.resume",
            approval_id=approval_id,
            thread_id=record.thread_id,
            decision=decision.decision,
            decided_by=decided_by,
        )
        return self._invoke(
            Command(resume=resume_value),
            thread_id=record.thread_id,
            run_id=None,
            trace=trace,
        )

    # --- Inspection ---------------------------------------------------------
    def thread_state(self, thread_id: str, principal: Principal) -> dict[str, Any]:
        """Current checkpointed state for a thread, tenant-scoped."""
        snapshot = self.workflow.graph.get_state(self._config(thread_id))
        values = dict(snapshot.values or {})
        if values and values.get("tenant_id") != principal.tenant_id:
            raise ApprovalNotFoundError(
                "Thread is not visible to this tenant", thread_id=thread_id
            )
        return {
            "thread_id": thread_id,
            "workflow": WORKFLOW_NAME,
            "next_nodes": list(snapshot.next or ()),
            "interrupted": bool(snapshot.next),
            "status": values.get("status"),
            "current_step": values.get("current_step"),
            "plan_steps": len(values.get("plan") or []),
            "usage": values.get("usage", {}),
            "approval_id": values.get("approval_id"),
            "checkpoint_id": (snapshot.config or {})
            .get("configurable", {})
            .get("checkpoint_id"),
        }

    def pending_approvals(self, principal: Principal) -> list[ApprovalRecord]:
        return self.approvals.list_pending(principal.tenant_id)

    # --- Internals ----------------------------------------------------------
    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }

    def _invoke(
        self,
        payload: Any,
        *,
        thread_id: str,
        run_id: str | None,
        trace: TraceContext,
    ) -> AgentRunResponse:
        """Invoke or resume the graph and project the result."""
        config = self._config(thread_id)
        started = time.perf_counter()

        with trace_scope(trace):
            with span("agent.run", thread_id=thread_id):
                try:
                    self.workflow.graph.invoke(payload, config)
                except NexusError:
                    raise
                except Exception as exc:
                    log.error(
                        "agent.run_failed",
                        thread_id=thread_id,
                        error=f"{type(exc).__name__}: {exc}"[:400],
                    )
                    snapshot = self.workflow.graph.get_state(config)
                    values = dict(snapshot.values or {})
                    values.setdefault("status", "failed")
                    values.setdefault(
                        "errors", [f"{type(exc).__name__}: {exc}"[:400]]
                    )
                    response = self._project(
                        values,
                        snapshot_next=tuple(snapshot.next or ()),
                        trace=trace,
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        run_id=run_id,
                        thread_id=thread_id,
                        forced_status="failed",
                    )
                    self._persist(response)
                    return response

            snapshot = self.workflow.graph.get_state(config)

        response = self._project(
            dict(snapshot.values or {}),
            snapshot_next=tuple(snapshot.next or ()),
            trace=trace,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            run_id=run_id,
            thread_id=thread_id,
        )
        self._persist(response)
        return response

    def _persist(self, response: AgentRunResponse) -> None:
        """Record the run outcome (creating the row if this was a resume)."""
        existing = self.runs.get(response.run_id, response.tenant_id)
        if existing is None:
            self.runs.create(
                run_id=response.run_id,
                tenant_id=response.tenant_id,
                thread_id=response.thread_id,
                query=response.answer[:200] or "(resumed run)",
                trace_id=response.trace_id,
            )
        self.runs.finish(
            run_id=response.run_id,
            status=response.status,
            response=response.model_dump(mode="json"),
        )

    def _project(
        self,
        values: dict[str, Any],
        *,
        snapshot_next: tuple[str, ...],
        trace: TraceContext,
        latency_ms: float,
        run_id: str | None,
        thread_id: str,
        forced_status: str | None = None,
    ) -> AgentRunResponse:
        """Map raw graph state onto the public response contract."""
        awaiting = "approval_gate" in snapshot_next
        status = forced_status or (
            "awaiting_approval" if awaiting else str(values.get("status") or "completed")
        )
        if status not in {"completed", "awaiting_approval", "rejected", "failed"}:
            status = "completed"

        pending_approval: ApprovalRecord | None = None
        approval_id = values.get("approval_id")
        if awaiting and approval_id:
            try:
                pending_approval = self.approvals.get(
                    str(approval_id), str(values.get("tenant_id") or "")
                )
            except ApprovalNotFoundError:  # pragma: no cover - defensive
                pending_approval = None

        usage_raw = values.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
            completion_tokens=int(usage_raw.get("completion_tokens", 0)),
            total_tokens=int(usage_raw.get("total_tokens", 0)),
            estimated_cost_usd=float(usage_raw.get("estimated_cost_usd", 0.0)),
            shadow_cost_usd=float(usage_raw.get("shadow_cost_usd", 0.0)),
        )

        validation = None
        raw_validation = values.get("validation") or {}
        if raw_validation:
            validation = ValidationReport(
                approved=bool(raw_validation.get("approved")),
                grounding=GroundingReport.model_validate(
                    raw_validation.get("grounding") or {"grounded": False}
                ),
                cross_check_models=list(raw_validation.get("cross_check_models") or []),
                agreement_score=raw_validation.get("agreement_score"),
                issues=[str(i) for i in (raw_validation.get("issues") or [])],
                verdict=str(raw_validation.get("verdict") or ""),
            )

        risk = str(values.get("risk") or RiskTier.LOW.value)
        try:
            risk_tier = RiskTier(risk)
        except ValueError:
            risk_tier = RiskTier.LOW

        return AgentRunResponse(
            run_id=str(run_id or values.get("run_id") or f"run_{uuid.uuid4().hex[:12]}"),
            thread_id=thread_id,
            tenant_id=str(values.get("tenant_id") or ""),
            status=status,  # type: ignore[arg-type]
            answer=str(values.get("answer") or ""),
            plan=[PlanStep.model_validate(step) for step in (values.get("plan") or [])],
            findings=[
                SpecialistFinding.model_validate(
                    {k: v for k, v in finding.items() if k in SpecialistFinding.model_fields}
                )
                for finding in (values.get("findings") or [])
            ],
            citations=[Citation.model_validate(c) for c in (values.get("citations") or [])],
            tool_invocations=[
                ToolInvocation.model_validate(
                    {
                        **inv,
                        "transport": inv.get("transport") or "in-process",
                    }
                )
                for inv in (values.get("tool_invocations") or [])
            ],
            validation=validation,
            pending_approval=pending_approval,
            executed_action=values.get("executed_action"),
            routing_decisions=[
                RoutingDecision.model_validate(
                    {k: v for k, v in d.items() if k in RoutingDecision.model_fields}
                )
                for d in (values.get("routing_decisions") or [])
            ],
            usage=usage,
            risk=risk_tier,
            steps=[
                AgentStepTrace(
                    node=sp.name.replace("node.", ""),
                    duration_ms=sp.duration_ms,
                    status=sp.status,
                    detail=sp.attributes,
                )
                for sp in trace.spans
                if sp.name.startswith("node.")
            ],
            trace_id=trace.trace_id,
            request_id=trace.request_id,
            total_latency_ms=round(latency_ms, 3),
        )
