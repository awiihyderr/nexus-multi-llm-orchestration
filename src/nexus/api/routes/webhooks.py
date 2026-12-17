"""Inbound webhook triggers for event-driven workflow execution.

Demonstrates the third way a workflow starts, after synchronous API calls and
background jobs: an external system (a document library change notification, a
permit portal status update, a scheduler tick) posts an event and the platform
queues the corresponding agent run.

Signature verification uses HMAC-SHA256 over the raw body with
:func:`hmac.compare_digest`, which is the same construction GitHub, Stripe and
Microsoft Graph use. It is optional here (no secret configured locally means
verification is skipped and the response says so) but the verification path is
real, not a placeholder.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

from nexus.api.deps import CurrentPrincipal, RuntimeDep, get_runtime
from nexus.observability import get_logger
from nexus.persistence.repositories import EventRepository, JobRepository
from nexus.schemas.agent import AgentRunRequest
from nexus.schemas.common import ExecutionPattern

log = get_logger(__name__)

router = APIRouter(prefix="/v1/webhooks", tags=["webhooks"])

SIGNATURE_HEADER = "X-Nexus-Signature"
SECRET_ENV = "NEXUS_WEBHOOK_SECRET"


class WebhookEvent(BaseModel):
    """Inbound event payload."""

    event_type: str = Field(
        min_length=3,
        max_length=80,
        description="e.g. 'document.updated', 'permit.status_changed', 'schedule.tick'",
    )
    source_system: str = Field(default="external", max_length=80)
    payload: dict[str, Any] = Field(default_factory=dict)
    trigger_query: str | None = Field(
        default=None,
        max_length=2000,
        description="If set, queues an agent run with this query.",
    )
    pattern: ExecutionPattern = ExecutionPattern.INDEPENDENT


def verify_signature(raw_body: bytes, provided: str | None) -> dict[str, Any]:
    """Verify the HMAC-SHA256 body signature when a secret is configured."""
    secret = os.environ.get(SECRET_ENV, "")
    if not secret:
        return {"verified": False, "reason": f"{SECRET_ENV} not configured; skipped"}
    if not provided:
        raise HTTPException(status_code=401, detail=f"Missing {SIGNATURE_HEADER} header")

    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    candidate = provided[7:] if provided.startswith("sha256=") else provided
    if not hmac.compare_digest(expected, candidate):
        log.warning("webhook.signature_invalid")
        raise HTTPException(status_code=401, detail="Invalid webhook signature")
    return {"verified": True, "algorithm": "hmac-sha256"}


@router.post("/events", status_code=202, summary="Receive an event and optionally trigger a run")
async def receive_event(
    request: Request,
    principal: CurrentPrincipal,
    runtime: RuntimeDep,
    signature: Annotated[str | None, Header(alias=SIGNATURE_HEADER)] = None,
) -> dict[str, Any]:
    """Record an inbound event; queue an agent run when one is requested.

    The event is persisted before any work is queued, so the trigger is
    auditable even if the queued run subsequently fails.
    """
    raw_body = await request.body()
    verification = verify_signature(raw_body, signature)

    try:
        event = WebhookEvent.model_validate_json(raw_body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid event body: {exc}") from exc

    events = EventRepository(runtime.deps.db)
    events.emit(
        tenant_id=principal.tenant_id,
        event_type=f"inbound.{event.event_type}",
        payload={
            "source_system": event.source_system,
            "signature": verification,
            **event.payload,
        },
    )

    response: dict[str, Any] = {
        "accepted": True,
        "event_type": event.event_type,
        "signature": verification,
        "triggered_run": None,
    }

    if event.trigger_query:
        run_request = AgentRunRequest(
            query=event.trigger_query,
            pattern=event.pattern,
            metadata={"triggered_by": event.event_type, "source": event.source_system},
        )
        jobs = JobRepository(runtime.deps.db)
        job_id = jobs.create(
            tenant_id=principal.tenant_id,
            kind=f"webhook:{event.event_type}",
            payload=run_request.model_dump(mode="json"),
        )

        # Executed inline: the local build has no worker process, and a job row
        # that is never drained would misrepresent the architecture.
        jobs.mark_running(job_id)
        try:
            result = get_runtime().run(run_request, principal=principal)
            jobs.mark_done(job_id, result.model_dump(mode="json"))
            response["triggered_run"] = {
                "job_id": job_id,
                "run_id": result.run_id,
                "thread_id": result.thread_id,
                "status": result.status,
                "awaiting_approval": result.status == "awaiting_approval",
                "approval_id": (
                    result.pending_approval.approval_id if result.pending_approval else None
                ),
            }
        except Exception as exc:
            jobs.mark_failed(job_id, f"{type(exc).__name__}: {exc}")
            response["triggered_run"] = {"job_id": job_id, "status": "failed"}
            log.error("webhook.run_failed", job_id=job_id, error=str(exc)[:300])

    log.info(
        "webhook.received",
        event_type=event.event_type,
        tenant_id=principal.tenant_id,
        triggered=bool(event.trigger_query),
    )
    return response


@router.get("/signature-recipe", summary="How to sign a webhook request")
def signature_recipe() -> dict[str, Any]:
    """Document the signing scheme so a caller can produce a valid signature."""
    return {
        "header": SIGNATURE_HEADER,
        "format": "sha256=<hex digest>",
        "algorithm": "HMAC-SHA256 over the raw request body",
        "secret_env_var": SECRET_ENV,
        "enabled": bool(os.environ.get(SECRET_ENV)),
        "python_example": (
            "import hmac, hashlib\n"
            "sig = 'sha256=' + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()"
        ),
    }
