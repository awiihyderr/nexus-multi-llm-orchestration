"""Model gateway contracts: messages, model specs, routing decisions, usage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nexus.schemas.common import LatencyClass, TaskType

Role = Literal["system", "user", "assistant", "tool"]


class ChatMessage(BaseModel):
    """A single turn in a chat completion request."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class ModelSpec(BaseModel):
    """Static capability + price card for one routable model.

    Prices are USD per 1M tokens, matching OpenRouter's published units, so cost
    estimation is a pure function of the spec and the usage returned upstream.
    """

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(description="OpenRouter model slug, e.g. 'qwen/qwen3-4b:free'.")
    label: str
    provider: str
    prompt_usd_per_mtok: float
    completion_usd_per_mtok: float
    context_window: int
    latency_class: LatencyClass
    quality: int = Field(ge=1, le=10, description="Hand-scored reasoning quality, 1-10.")
    strengths: list[TaskType] = Field(default_factory=list)
    is_free: bool = False
    supports_json_mode: bool = True
    emits_reasoning: bool = Field(
        default=False,
        description=(
            "Model streams a separate chain-of-thought channel before any answer "
            "content. Such models return EMPTY content when the token budget is "
            "exhausted by reasoning, so they need a larger floor."
        ),
    )
    min_viable_output_tokens: int = Field(
        default=32,
        ge=1,
        description=(
            "Smallest completion budget at which this model reliably emits answer "
            "content. Measured empirically (see scripts/probe_models.py); the router "
            "treats it as a hard constraint, like the context window."
        ),
    )
    notes: str = ""

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Exact cost for a known token split."""
        return round(
            (prompt_tokens / 1_000_000.0) * self.prompt_usd_per_mtok
            + (completion_tokens / 1_000_000.0) * self.completion_usd_per_mtok,
            8,
        )

    def worst_case_cost_usd(self, prompt_tokens: int, max_output_tokens: int) -> float:
        """Upper bound used by the pre-flight budget guard."""
        return self.estimate_cost_usd(prompt_tokens, max_output_tokens)


class TokenUsage(BaseModel):
    """Token counts plus a two-track cost record.

    ``estimated_cost_usd`` is *billable* spend: it is zero for mock and
    cache-hit responses because no money left the account. ``shadow_cost_usd``
    is what the same call would have cost live, which is what makes offline
    development cost-aware -- you can see the price of a workflow before ever
    enabling live mode.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = Field(
        default=0.0, description="Actual billable USD (0.0 for mock/cache responses)."
    )
    shadow_cost_usd: float = Field(
        default=0.0, description="USD this call would have cost against live pricing."
    )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_usd=round(self.estimated_cost_usd + other.estimated_cost_usd, 8),
            shadow_cost_usd=round(self.shadow_cost_usd + other.shadow_cost_usd, 8),
        )

    @classmethod
    def zero(cls) -> "TokenUsage":
        return cls()


class RoutingDecision(BaseModel):
    """Why the router chose a given model -- surfaced in responses and evals."""

    model_config = ConfigDict(frozen=True)

    selected_model: str
    task_type: TaskType
    pattern: str
    candidates_considered: list[str] = Field(default_factory=list)
    rejected: dict[str, str] = Field(
        default_factory=dict, description="model_id -> human-readable rejection reason."
    )
    score: float = 0.0
    rationale: str = ""
    fallback_chain: list[str] = Field(default_factory=list)


class LLMRequest(BaseModel):
    """Normalised, provider-agnostic completion request."""

    messages: list[ChatMessage]
    task_type: TaskType = TaskType.REASONING
    latency_class: LatencyClass = LatencyClass.STANDARD
    max_output_tokens: int | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    model_override: str | None = Field(
        default=None, description="Pin a specific model, bypassing router scoring."
    )
    exclude_models: list[str] = Field(
        default_factory=list,
        description=(
            "Models this request must never use, as a hard routing constraint that "
            "also filters the fallback chain. Used to keep a cross-check validator "
            "independent of the models that produced the answer under review."
        ),
    )
    json_mode: bool = False
    require_free: bool = Field(
        default=False, description="Restrict routing to zero-cost models only."
    )
    purpose: str = Field(default="generic", description="Metering label, e.g. 'planner'.")

    def prompt_text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)


class LLMResponse(BaseModel):
    """Normalised completion response plus full cost/latency/provenance metadata."""

    content: str
    model_used: str
    routing: RoutingDecision
    usage: TokenUsage
    latency_ms: float
    source: Literal["live", "cache", "mock"] = "mock"
    finish_reason: str = "stop"
    attempts: int = 1
    fallback_used: bool = False
    raw: dict[str, Any] = Field(default_factory=dict, exclude=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MultiModelResult(BaseModel):
    """Result of a parallel / sequential / collaborative multi-model execution."""

    pattern: str
    responses: list[LLMResponse]
    consensus: str | None = Field(
        default=None, description="Synthesised answer for collaborative runs."
    )
    agreement_score: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Lexical agreement across model outputs."
    )
    validator_verdict: str | None = None
    aggregate_usage: TokenUsage = Field(default_factory=TokenUsage.zero)
    total_latency_ms: float = 0.0
