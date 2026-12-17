"""Human-in-the-loop approval contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nexus.schemas.common import RiskTier


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"
    EXPIRED = "expired"


class ProposedAction(BaseModel):
    """A side-effecting action the agent wants to take, awaiting human sign-off.

    The agent never executes one of these directly; it emits the proposal, the
    graph interrupts, and execution only continues once a decision is recorded.
    """

    model_config = ConfigDict(frozen=True)

    action_type: str = Field(description="e.g. 'submit_permit_application', 'update_sop'.")
    target_system: str = Field(default="sharepoint_mock")
    risk: RiskTier = RiskTier.HIGH
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    reversible: bool = False
    estimated_cost_usd: float = 0.0
    justification: str = ""


class ApprovalRecord(BaseModel):
    """Persisted approval request + decision audit trail."""

    approval_id: str
    tenant_id: str
    thread_id: str = Field(description="LangGraph thread the interrupt belongs to.")
    workflow: str = "enterprise_agent"
    status: ApprovalStatus = ApprovalStatus.PENDING
    action: ProposedAction
    requested_by: str = "agent:planner"
    requested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decided_by: str | None = None
    decided_at: datetime | None = None
    decision_reason: str | None = None
    edited_payload: dict[str, Any] | None = Field(
        default=None, description="Human-modified payload when status == 'edited'."
    )
    trace_id: str | None = None


class ApprovalDecisionRequest(BaseModel):
    """Inbound payload for approve / reject / edit."""

    decision: Literal["approve", "reject", "edit"]
    reason: str = Field(default="", max_length=2000)
    edited_payload: dict[str, Any] | None = Field(
        default=None,
        description="Required for 'edit': replaces the proposed action payload before resume.",
    )
    decided_by: str = Field(default="", description="Defaults to the authenticated principal.")


class ApprovalListResponse(BaseModel):
    pending: list[ApprovalRecord] = Field(default_factory=list)
    count: int = 0
