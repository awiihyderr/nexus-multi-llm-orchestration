"""Human-in-the-loop approval endpoints.

Three verbs on a pending approval -- **approve**, **reject** and **edit** --
exposed both as one generic decision endpoint (convenient for clients) and as
explicit sub-resources (convenient for curl demos and for restricting
permissions per verb at a gateway).

Deciding an approval *resumes the interrupted LangGraph thread in the same
request*, so the response is the completed run, not an acknowledgement. That is
deliberate: a client gets the outcome of its decision, including what the action
actually did, rather than having to poll for it.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from nexus.api.deps import CurrentPrincipal, RuntimeDep, require_scope
from nexus.observability import get_logger
from nexus.schemas.agent import AgentRunResponse
from nexus.schemas.approvals import (
    ApprovalDecisionRequest,
    ApprovalListResponse,
    ApprovalRecord,
)
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

router = APIRouter(prefix="/v1/approvals", tags=["human-in-the-loop"])

DecideScope = Annotated[Principal, Depends(require_scope("approvals:decide"))]
ReadScope = Annotated[Principal, Depends(require_scope("approvals:read"))]


@router.get("", response_model=ApprovalListResponse, summary="List pending approvals")
def list_pending(principal: ReadScope, runtime: RuntimeDep) -> ApprovalListResponse:
    """Approvals awaiting a decision, scoped to the caller's tenant."""
    pending = runtime.approvals.list_pending(principal.tenant_id)
    return ApprovalListResponse(pending=pending, count=len(pending))


@router.get("/{approval_id}", response_model=ApprovalRecord, summary="Inspect one approval")
def get_approval(
    approval_id: str, principal: ReadScope, runtime: RuntimeDep
) -> ApprovalRecord:
    """Full approval record including the proposed action and its payload."""
    return runtime.approvals.get(approval_id, principal.tenant_id)


@router.post(
    "/{approval_id}/decision",
    response_model=AgentRunResponse,
    summary="Approve, reject or edit a pending action",
)
def decide(
    approval_id: str,
    decision: ApprovalDecisionRequest,
    principal: DecideScope,
    runtime: RuntimeDep,
) -> AgentRunResponse:
    """Record the decision and resume the interrupted workflow.

    * ``approve`` - execute the action as proposed.
    * ``edit``    - execute with ``edited_payload`` instead; the payload is
      re-validated against the tool schema, because a human-typed payload is
      still untrusted input.
    * ``reject``  - execute nothing; the run finalises as ``rejected``.
    """
    return runtime.resume(approval_id=approval_id, decision=decision, principal=principal)


@router.post(
    "/{approval_id}/approve",
    response_model=AgentRunResponse,
    summary="Approve as proposed",
)
def approve(
    approval_id: str,
    principal: DecideScope,
    runtime: RuntimeDep,
    reason: str = "",
) -> AgentRunResponse:
    return runtime.resume(
        approval_id=approval_id,
        decision=ApprovalDecisionRequest(decision="approve", reason=reason),
        principal=principal,
    )


@router.post(
    "/{approval_id}/reject",
    response_model=AgentRunResponse,
    summary="Reject the proposed action",
)
def reject(
    approval_id: str,
    principal: DecideScope,
    runtime: RuntimeDep,
    reason: str = "",
) -> AgentRunResponse:
    return runtime.resume(
        approval_id=approval_id,
        decision=ApprovalDecisionRequest(decision="reject", reason=reason),
        principal=principal,
    )


@router.post(
    "/{approval_id}/edit",
    response_model=AgentRunResponse,
    summary="Approve with an edited payload",
)
def edit(
    approval_id: str,
    edited_payload: dict[str, Any],
    principal: DecideScope,
    runtime: RuntimeDep,
    reason: str = "",
) -> AgentRunResponse:
    return runtime.resume(
        approval_id=approval_id,
        decision=ApprovalDecisionRequest(
            decision="edit", reason=reason, edited_payload=edited_payload
        ),
        principal=principal,
    )


@router.get("/threads/{thread_id}/history", summary="Approval history for a thread")
def thread_history(
    thread_id: str, principal: CurrentPrincipal, runtime: RuntimeDep
) -> dict[str, Any]:
    """Every approval raised on one thread, decided or not -- the audit trail."""
    records = runtime.approvals.list_for_thread(thread_id, principal.tenant_id)
    return {
        "thread_id": thread_id,
        "count": len(records),
        "approvals": [r.model_dump(mode="json") for r in records],
    }
