"""Task-, cost- and latency-aware model routing.

The router is a deterministic scoring function, not a model call. That matters
for three reasons: routing is free, routing is reproducible (so it can be
asserted in the eval suite as "routing accuracy"), and routing decisions are
explainable -- every selection carries the candidate set, the per-candidate
rejection reasons, and the score that won.

Scoring model
-------------
Each surviving candidate gets a weighted score in ``[0, 1]``:

* **capability** (0.40) - does the model list this ``TaskType`` as a strength,
  plus its hand-scored quality, biased by how much the task rewards quality.
* **cost** (0.35) - cheapest candidate scores 1.0, most expensive 0.0.
* **latency** (0.25) - exact ``LatencyClass`` match scores 1.0; being *faster*
  than requested is mildly rewarded, being slower is penalised.

Hard constraints are applied *before* scoring (free-only mode, context window,
per-request cost ceiling) so an affordable-but-unsuitable model can never be
chosen by a high score alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from nexus.errors import ModelNotAvailableError
from nexus.gateway import catalog
from nexus.observability import get_logger
from nexus.schemas.common import LatencyClass, TaskType
from nexus.schemas.llm import LLMRequest, ModelSpec, RoutingDecision

log = get_logger(__name__)

# Relative weight of answer quality per task type (0 = cost dominates,
# 1 = quality dominates). Encodes the product decision that a routing
# classification is not worth a frontier model but a permitting analysis is.
QUALITY_BIAS: dict[TaskType, float] = {
    TaskType.CLASSIFICATION: 0.15,
    TaskType.EXTRACTION: 0.30,
    TaskType.SUMMARIZATION: 0.45,
    TaskType.REASONING: 0.85,
    TaskType.DRAFTING: 0.70,
    TaskType.VALIDATION: 0.80,
    TaskType.CODE: 0.75,
}

_LATENCY_RANK: dict[LatencyClass, int] = {
    LatencyClass.REALTIME: 0,
    LatencyClass.STANDARD: 1,
    LatencyClass.BATCH: 2,
}

W_CAPABILITY = 0.40
W_COST = 0.35
W_LATENCY = 0.25


@dataclass(frozen=True)
class ScoredCandidate:
    """One candidate model with its component scores (kept for explainability)."""

    spec: ModelSpec
    capability: float
    cost: float
    latency: float
    total: float


class ModelRouter:
    """Selects a model (and a fallback chain) for a normalised LLM request."""

    def __init__(self, models: list[ModelSpec] | None = None) -> None:
        self.models = models if models is not None else catalog.list_models()

    # --- Public API ---------------------------------------------------------
    def route(
        self,
        request: LLMRequest,
        *,
        prompt_tokens: int,
        max_output_tokens: int,
        max_cost_usd: float | None = None,
    ) -> RoutingDecision:
        """Choose a model for ``request``.

        Args:
            request: the normalised completion request.
            prompt_tokens: estimated prompt size (drives context + cost checks).
            max_output_tokens: clamped completion ceiling.
            max_cost_usd: per-request spend ceiling; candidates whose worst-case
                cost exceeds it are rejected before scoring.

        Returns:
            A :class:`RoutingDecision` carrying the winner, the full candidate
            list, per-candidate rejection reasons and the fallback chain.
        """
        if request.model_override:
            spec = catalog.require_model(request.model_override)
            return RoutingDecision(
                selected_model=spec.model_id,
                task_type=request.task_type,
                pattern="override",
                candidates_considered=[spec.model_id],
                score=1.0,
                rationale=f"Explicit model override requested ({spec.model_id}).",
                fallback_chain=[
                    m
                    for m in catalog.fallback_chain(
                        spec.model_id, free_only=request.require_free
                    )
                    if m not in set(request.exclude_models)
                ],
            )

        rejected: dict[str, str] = {}
        eligible: list[ModelSpec] = []
        required_context = prompt_tokens + max_output_tokens

        excluded = set(request.exclude_models)
        for spec in self.models:
            if spec.model_id in excluded:
                rejected[spec.model_id] = "explicitly excluded by the caller"
                continue
            if request.require_free and not spec.is_free:
                rejected[spec.model_id] = "free-only mode: model is paid"
                continue
            if spec.context_window < required_context:
                rejected[spec.model_id] = (
                    f"context window {spec.context_window} < required {required_context}"
                )
                continue
            if spec.min_viable_output_tokens > max_output_tokens:
                # Reasoning models spend the completion budget on a separate
                # chain-of-thought channel and return empty content if it runs
                # out. Sending one a budget below its measured floor is a
                # guaranteed empty answer, so it is a hard constraint.
                rejected[spec.model_id] = (
                    f"needs at least {spec.min_viable_output_tokens} output tokens to "
                    f"emit content, budget is {max_output_tokens}"
                )
                continue
            if max_cost_usd is not None:
                worst = spec.worst_case_cost_usd(prompt_tokens, max_output_tokens)
                if worst > max_cost_usd:
                    rejected[spec.model_id] = (
                        f"worst-case cost ${worst:.6f} exceeds ceiling ${max_cost_usd:.6f}"
                    )
                    continue
            if request.json_mode and not spec.supports_json_mode:
                rejected[spec.model_id] = "model does not support JSON mode"
                continue
            eligible.append(spec)

        if not eligible:
            raise ModelNotAvailableError(
                "No catalog model satisfies the routing constraints",
                task_type=request.task_type.value,
                require_free=request.require_free,
                required_context=required_context,
                max_cost_usd=max_cost_usd,
                rejected=rejected,
            )

        scored = self._score_all(
            eligible,
            task_type=request.task_type,
            latency_class=request.latency_class,
            prompt_tokens=prompt_tokens,
            max_output_tokens=max_output_tokens,
        )
        winner = scored[0]

        decision = RoutingDecision(
            selected_model=winner.spec.model_id,
            task_type=request.task_type,
            pattern=request.purpose,
            candidates_considered=[c.spec.model_id for c in scored],
            rejected=rejected,
            score=round(winner.total, 4),
            rationale=self._explain(winner, request, scored),
            fallback_chain=[
                m
                for m in catalog.fallback_chain(
                    winner.spec.model_id, free_only=request.require_free
                )
                if m not in excluded
            ],
        )
        log.debug(
            "router.selected",
            model=decision.selected_model,
            task_type=request.task_type.value,
            score=decision.score,
            candidates=len(scored),
            rejected=len(rejected),
        )
        return decision

    def rank(
        self,
        request: LLMRequest,
        *,
        prompt_tokens: int,
        max_output_tokens: int,
        limit: int = 3,
        max_cost_usd: float | None = None,
    ) -> list[str]:
        """Top-``limit`` models for a request -- used to build parallel fan-outs.

        Picks one model per provider family first so a parallel cross-check gets
        genuinely independent opinions rather than three sizes of the same model.
        """
        decision = self.route(
            request,
            prompt_tokens=prompt_tokens,
            max_output_tokens=max_output_tokens,
            max_cost_usd=max_cost_usd,
        )
        ordered = decision.candidates_considered
        chosen: list[str] = []
        seen_providers: set[str] = set()
        for model_id in ordered:
            spec = catalog.get_model(model_id)
            if spec is None or spec.provider in seen_providers:
                continue
            chosen.append(model_id)
            seen_providers.add(spec.provider)
            if len(chosen) >= limit:
                break
        # Backfill if provider diversity left us short.
        for model_id in ordered:
            if len(chosen) >= limit:
                break
            if model_id not in chosen:
                chosen.append(model_id)
        return chosen

    # --- Scoring ------------------------------------------------------------
    def _score_all(
        self,
        eligible: list[ModelSpec],
        *,
        task_type: TaskType,
        latency_class: LatencyClass,
        prompt_tokens: int,
        max_output_tokens: int,
    ) -> list[ScoredCandidate]:
        costs = {
            s.model_id: s.worst_case_cost_usd(prompt_tokens, max_output_tokens)
            for s in eligible
        }
        cheapest, dearest = min(costs.values()), max(costs.values())
        spread = dearest - cheapest

        scored: list[ScoredCandidate] = []
        for spec in eligible:
            capability = self._capability_score(spec, task_type)
            cost = 1.0 if spread <= 0 else 1.0 - ((costs[spec.model_id] - cheapest) / spread)
            latency = self._latency_score(spec, latency_class)
            total = W_CAPABILITY * capability + W_COST * cost + W_LATENCY * latency
            scored.append(
                ScoredCandidate(
                    spec=spec,
                    capability=round(capability, 4),
                    cost=round(cost, 4),
                    latency=round(latency, 4),
                    total=total,
                )
            )

        # Deterministic tie-break: score desc, then free tier, then cheaper,
        # then slug (so the same inputs always yield the same model).
        scored.sort(
            key=lambda c: (
                -c.total,
                not c.spec.is_free,
                catalog.blended_price(c.spec),
                c.spec.model_id,
            )
        )
        return scored

    @staticmethod
    def _capability_score(spec: ModelSpec, task_type: TaskType) -> float:
        """Blend declared task fit with the model's general quality score."""
        bias = QUALITY_BIAS.get(task_type, 0.5)
        fit = 1.0 if task_type in spec.strengths else 0.35
        quality = spec.quality / 10.0
        return (1.0 - bias) * fit + bias * quality

    @staticmethod
    def _latency_score(spec: ModelSpec, requested: LatencyClass) -> float:
        """1.0 on exact match; small bonus for faster, real penalty for slower."""
        delta = _LATENCY_RANK[spec.latency_class] - _LATENCY_RANK[requested]
        if delta == 0:
            return 1.0
        if delta < 0:  # model is faster than required
            return 0.9
        return max(0.0, 1.0 - 0.45 * delta)

    @staticmethod
    def _explain(
        winner: ScoredCandidate, request: LLMRequest, scored: list[ScoredCandidate]
    ) -> str:
        runner_up = scored[1] if len(scored) > 1 else None
        parts = [
            f"Selected {winner.spec.model_id} for task_type={request.task_type.value} "
            f"(score {winner.total:.3f}: capability {winner.capability:.2f}, "
            f"cost {winner.cost:.2f}, latency {winner.latency:.2f})."
        ]
        if winner.spec.is_free:
            parts.append("Zero-cost tier, so billable spend for this step is $0.00.")
        if request.require_free:
            parts.append("Free-only constraint was active.")
        if runner_up is not None:
            parts.append(
                f"Runner-up {runner_up.spec.model_id} scored {runner_up.total:.3f}."
            )
        return " ".join(parts)
