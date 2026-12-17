"""Agent runtime contracts: run requests, plans, findings, validation, responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nexus.schemas.approvals import ApprovalRecord
from nexus.schemas.common import ExecutionPattern, LatencyClass, RiskTier, TaskType
from nexus.schemas.llm import RoutingDecision, TokenUsage
from nexus.schemas.rag import Citation, GroundingReport


class PlanStep(BaseModel):
    """One unit of work emitted by the Planner agent."""

    model_config = ConfigDict(frozen=True)

    step_id: str
    description: str
    assigned_agent: str = Field(description="Specialist role that should execute this step.")
    task_type: TaskType = TaskType.REASONING
    requires_retrieval: bool = True
    tool_calls: list[str] = Field(default_factory=list, description="MCP tool names to invoke.")


class ToolInvocation(BaseModel):
    """Record of one MCP tool call made during a run."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    result: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = 0.0
    transport: Literal["mcp-stdio", "in-process"] = "in-process"


class SpecialistFinding(BaseModel):
    """A domain specialist's grounded contribution to the final answer."""

    agent: str
    step_id: str
    content: str
    citations: list[Citation] = Field(default_factory=list)
    model_used: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ValidationReport(BaseModel):
    """Reviewer/Validator agent output, including multi-model cross-check."""

    approved: bool
    grounding: GroundingReport
    cross_check_models: list[str] = Field(default_factory=list)
    agreement_score: float | None = None
    issues: list[str] = Field(default_factory=list)
    verdict: str = ""


class AgentStepTrace(BaseModel):
    """Flattened per-node timing for the response payload."""

    node: str
    duration_ms: float
    status: str = "ok"
    detail: dict[str, Any] = Field(default_factory=dict)


class AgentRunRequest(BaseModel):
    """Inbound request to execute the multi-agent workflow."""

    query: str = Field(min_length=3, max_length=4000)
    thread_id: str | None = Field(
        default=None, description="Reuse to continue an existing stateful session."
    )
    pattern: ExecutionPattern = Field(
        default=ExecutionPattern.INDEPENDENT,
        description="Multi-model execution pattern for specialist steps.",
    )
    latency_class: LatencyClass = LatencyClass.STANDARD
    require_free_models: bool = Field(
        default=False, description="Force zero-cost routing for this run."
    )
    max_output_tokens: int | None = None
    domain_hint: str | None = Field(
        default=None, description="Optional hint: architecture|engineering|permitting|sop"
    )
    allow_actions: bool = Field(
        default=True, description="Permit the agent to propose side-effecting actions."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRunResponse(BaseModel):
    """Complete, auditable result of one agent run."""

    run_id: str
    thread_id: str
    tenant_id: str
    status: Literal["completed", "awaiting_approval", "rejected", "failed"]
    answer: str = ""
    plan: list[PlanStep] = Field(default_factory=list)
    findings: list[SpecialistFinding] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_invocations: list[ToolInvocation] = Field(default_factory=list)
    validation: ValidationReport | None = None
    pending_approval: ApprovalRecord | None = None
    executed_action: dict[str, Any] | None = None
    routing_decisions: list[RoutingDecision] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage.zero)
    risk: RiskTier = RiskTier.LOW
    steps: list[AgentStepTrace] = Field(default_factory=list)
    trace_id: str = ""
    request_id: str = ""
    total_latency_ms: float = 0.0
