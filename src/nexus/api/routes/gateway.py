"""Direct model-gateway endpoints: routing preview and multi-model execution.

These expose the orchestration layer *without* the agent graph, which is what
makes the four execution patterns demonstrable in isolation:

* ``POST /v1/gateway/route`` is a **free dry run** -- it returns the model the
  router would pick, the full candidate set, every rejection reason and the
  fallback chain, without calling a model at all.
* ``POST /v1/gateway/complete`` runs a completion under a chosen pattern and
  returns every participating model's output plus the ensemble's cost.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from nexus.api.deps import bootstrap, enforce_quota, require_scope
from nexus.gateway.mock import estimate_tokens
from nexus.gateway.orchestrator import MultiModelOrchestrator
from nexus.schemas.common import ExecutionPattern, LatencyClass, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest
from nexus.schemas.tenancy import Principal

router = APIRouter(prefix="/v1/gateway", tags=["gateway"])

RunScope = Annotated[Principal, Depends(require_scope("agents:run"))]
QuotaChecked = Annotated[Principal, Depends(enforce_quota)]


class RoutePreviewRequest(BaseModel):
    """Routing dry-run request (no model is called)."""

    prompt: str = Field(min_length=1, max_length=8000)
    task_type: TaskType = TaskType.REASONING
    latency_class: LatencyClass = LatencyClass.STANDARD
    max_output_tokens: int | None = None
    require_free: bool = False


class CompletionRequest(BaseModel):
    """Multi-model completion request."""

    prompt: str = Field(min_length=1, max_length=8000)
    system: str | None = None
    pattern: ExecutionPattern = ExecutionPattern.INDEPENDENT
    task_type: TaskType = TaskType.REASONING
    latency_class: LatencyClass = LatencyClass.STANDARD
    max_output_tokens: int | None = Field(
        default=None, description="Clamped to MAX_OUTPUT_TOKENS_HARD_CAP."
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    require_free: bool = Field(
        default=False, description="Restrict routing to zero-cost models."
    )
    fanout: int = Field(default=2, ge=1, le=4)
    model_override: str | None = None


def _build_request(payload: CompletionRequest) -> LLMRequest:
    messages: list[ChatMessage] = []
    if payload.system:
        messages.append(ChatMessage(role="system", content=payload.system))
    messages.append(ChatMessage(role="user", content=payload.prompt))
    return LLMRequest(
        messages=messages,
        task_type=payload.task_type,
        latency_class=payload.latency_class,
        max_output_tokens=payload.max_output_tokens,
        temperature=payload.temperature,
        require_free=payload.require_free,
        model_override=payload.model_override,
        purpose="api_completion",
    )


@router.post("/route", summary="Preview the routing decision (no model call)")
def preview_route(payload: RoutePreviewRequest, principal: RunScope) -> dict[str, Any]:
    """Show which model would be selected and why -- costs nothing."""
    deps = bootstrap()
    request = LLMRequest(
        messages=[ChatMessage(role="user", content=payload.prompt)],
        task_type=payload.task_type,
        latency_class=payload.latency_class,
        max_output_tokens=payload.max_output_tokens,
        require_free=payload.require_free,
        purpose="route_preview",
    )
    max_tokens = deps.settings.clamp_output_tokens(payload.max_output_tokens)
    prompt_tokens = estimate_tokens(payload.prompt)
    ceiling = deps.gateway.budget.request_ceiling(principal.tenant_id)

    decision = deps.gateway.router.route(
        request,
        prompt_tokens=prompt_tokens,
        max_output_tokens=max_tokens,
        max_cost_usd=None if deps.settings.mock_llm else ceiling,
    )
    from nexus.gateway import catalog

    spec = catalog.require_model(decision.selected_model)
    return {
        "decision": decision.model_dump(mode="json"),
        "estimates": {
            "prompt_tokens": prompt_tokens,
            "max_output_tokens": max_tokens,
            "worst_case_cost_usd": spec.worst_case_cost_usd(prompt_tokens, max_tokens),
            "request_ceiling_usd": round(ceiling, 8),
            "is_free_model": spec.is_free,
        },
    }


@router.post("/complete", summary="Run a completion under an execution pattern")
def complete(
    payload: CompletionRequest, principal: RunScope, _quota: QuotaChecked
) -> dict[str, Any]:
    """Execute independent / parallel / sequential / collaborative completion."""
    deps = bootstrap()
    orchestrator = MultiModelOrchestrator(deps.gateway)
    result = orchestrator.execute(
        _build_request(payload),
        pattern=payload.pattern,
        tenant_id=principal.tenant_id,
        principal_id=principal.principal_id,
        fanout=payload.fanout,
    )
    return {
        "pattern": result.pattern,
        "consensus": result.consensus,
        "agreement_score": result.agreement_score,
        "validator_verdict": result.validator_verdict,
        "models_used": [r.model_used for r in result.responses],
        "responses": [
            {
                "model": r.model_used,
                "source": r.source,
                "content": r.content,
                "latency_ms": r.latency_ms,
                "finish_reason": r.finish_reason,
                "fallback_used": r.fallback_used,
                "usage": r.usage.model_dump(mode="json"),
                "routing": r.routing.model_dump(mode="json"),
            }
            for r in result.responses
        ],
        "aggregate_usage": result.aggregate_usage.model_dump(mode="json"),
        "total_latency_ms": result.total_latency_ms,
    }
