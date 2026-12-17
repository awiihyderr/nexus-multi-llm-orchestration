"""Multi-model execution patterns over the gateway.

Four patterns, one interface. Each returns a :class:`MultiModelResult` carrying
every individual response plus aggregate usage, so a caller can always see what
each model said and what the ensemble cost.

================  ========================================================
Pattern           Behaviour
================  ========================================================
``independent``   One routed model, one call. The cheap default.
``parallel``      *N* provider-diverse models answer the same prompt
                  concurrently; all answers returned with an agreement score.
``sequential``    Model A drafts, model B refines A's draft. Used when a cheap
                  model can do the bulk and a stronger one only polishes.
``collaborative`` Parallel generation, then a *validator* model adjudicates the
                  candidates and synthesises one answer with a verdict.
================  ========================================================

Agreement scoring
-----------------
Agreement is token-level Jaccard similarity over content words, averaged across
all response pairs. It is intentionally lexical and model-free: it costs nothing,
it is deterministic, and it answers the operational question ("did independent
models converge?") well enough to gate a retry or escalate to a human.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import Sequence

from nexus.gateway.service import ModelGateway
from nexus.observability import get_logger, span
from nexus.observability.tracing import TraceContext, current_trace, trace_scope
from nexus.schemas.common import ExecutionPattern, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest, LLMResponse, MultiModelResult, TokenUsage

log = get_logger(__name__)

_STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these", "those", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "their", "there", "here", "which", "who", "whom", "whose", "what", "not", "no", "nor", "so", "such", "very", "can", "could", "should", "would", "may", "might", "must", "will", "shall", "do", "does", "did"]
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.]*")

MAX_PARALLEL_WORKERS = 4


def _content_tokens(text: str) -> set[str]:
    """Lower-cased content words, stopwords and citation markers removed."""
    stripped = re.sub(r"\[\d+\]", " ", text.lower())
    return {w for w in _WORD_RE.findall(stripped) if w not in _STOPWORDS and len(w) > 2}


def agreement_score(texts: Sequence[str]) -> float:
    """Mean pairwise Jaccard similarity across response texts (0.0-1.0)."""
    token_sets = [_content_tokens(t) for t in texts if t and t.strip()]
    token_sets = [ts for ts in token_sets if ts]
    if len(token_sets) < 2:
        return 1.0 if token_sets else 0.0
    scores: list[float] = []
    for left, right in combinations(token_sets, 2):
        union = left | right
        if not union:
            continue
        scores.append(len(left & right) / len(union))
    return round(sum(scores) / len(scores), 4) if scores else 0.0


class MultiModelOrchestrator:
    """Executes a prompt across models using a chosen coordination pattern."""

    def __init__(self, gateway: ModelGateway) -> None:
        self.gateway = gateway

    # --- Entry point --------------------------------------------------------
    def execute(
        self,
        request: LLMRequest,
        *,
        pattern: ExecutionPattern,
        tenant_id: str,
        principal_id: str | None = None,
        run_id: str | None = None,
        fanout: int = 2,
    ) -> MultiModelResult:
        """Run ``request`` under ``pattern`` and return every model's output."""
        started = time.perf_counter()
        with span("multimodel.execute", pattern=pattern.value, fanout=fanout):
            if pattern is ExecutionPattern.INDEPENDENT:
                result = self._independent(request, tenant_id, principal_id, run_id)
            elif pattern is ExecutionPattern.PARALLEL:
                result = self._parallel(request, tenant_id, principal_id, run_id, fanout)
            elif pattern is ExecutionPattern.SEQUENTIAL:
                result = self._sequential(request, tenant_id, principal_id, run_id)
            elif pattern is ExecutionPattern.COLLABORATIVE:
                result = self._collaborative(request, tenant_id, principal_id, run_id, fanout)
            else:  # pragma: no cover - exhaustive over the StrEnum
                raise ValueError(f"Unsupported execution pattern: {pattern}")

        result.total_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        result.aggregate_usage = self._sum_usage(result.responses)
        log.info(
            "multimodel.done",
            pattern=pattern.value,
            models=[r.model_used for r in result.responses],
            agreement=result.agreement_score,
            cost_usd=result.aggregate_usage.estimated_cost_usd,
            latency_ms=result.total_latency_ms,
        )
        return result

    # --- Patterns -----------------------------------------------------------
    def _independent(
        self,
        request: LLMRequest,
        tenant_id: str,
        principal_id: str | None,
        run_id: str | None,
    ) -> MultiModelResult:
        response = self.gateway.complete(
            request, tenant_id=tenant_id, principal_id=principal_id, run_id=run_id
        )
        return MultiModelResult(
            pattern=ExecutionPattern.INDEPENDENT.value,
            responses=[response],
            consensus=response.content,
            agreement_score=1.0,
        )

    def _parallel(
        self,
        request: LLMRequest,
        tenant_id: str,
        principal_id: str | None,
        run_id: str | None,
        fanout: int,
    ) -> MultiModelResult:
        """Fan out to provider-diverse models concurrently."""
        models = self._pick_models(request, fanout)
        responses = self._fan_out(request, models, tenant_id, principal_id, run_id)
        if not responses:
            raise RuntimeError("Parallel execution produced no successful responses")
        score = agreement_score([r.content for r in responses])
        # The highest-quality model's answer is the one surfaced; the others
        # remain available for audit and for the agreement signal.
        return MultiModelResult(
            pattern=ExecutionPattern.PARALLEL.value,
            responses=responses,
            consensus=responses[0].content,
            agreement_score=score,
        )

    def _sequential(
        self,
        request: LLMRequest,
        tenant_id: str,
        principal_id: str | None,
        run_id: str | None,
    ) -> MultiModelResult:
        """Draft with the routed model, then refine with a different provider."""
        draft = self.gateway.complete(
            request, tenant_id=tenant_id, principal_id=principal_id, run_id=run_id
        )

        refiner_models = self._viable(
            [m for m in draft.routing.fallback_chain if m != draft.model_used], request
        )
        refine_request = request.model_copy(
            update={
                "messages": [
                    *request.messages,
                    ChatMessage(role="assistant", content=draft.content),
                    ChatMessage(
                        role="user",
                        content=(
                            "Refine the answer above. Keep every citation marker "
                            "exactly as it appears, remove any claim not supported "
                            "by the evidence, and tighten the wording. Return only "
                            "the improved answer."
                        ),
                    ),
                ],
                "model_override": refiner_models[0] if refiner_models else None,
                "purpose": f"{request.purpose}_refine",
            }
        )
        refined = self.gateway.complete(
            refine_request, tenant_id=tenant_id, principal_id=principal_id, run_id=run_id
        )
        return MultiModelResult(
            pattern=ExecutionPattern.SEQUENTIAL.value,
            responses=[draft, refined],
            consensus=refined.content,
            agreement_score=agreement_score([draft.content, refined.content]),
        )

    def _collaborative(
        self,
        request: LLMRequest,
        tenant_id: str,
        principal_id: str | None,
        run_id: str | None,
        fanout: int,
    ) -> MultiModelResult:
        """Parallel generation, then an independent validator adjudicates."""
        models = self._pick_models(request, max(2, fanout))
        candidates = self._fan_out(request, models, tenant_id, principal_id, run_id)
        if not candidates:
            raise RuntimeError("Collaborative execution produced no candidate answers")

        score = agreement_score([c.content for c in candidates])

        # The judge must not be one of the generators, so the cross-check is
        # genuinely independent.
        generator_ids = {c.model_used for c in candidates}
        judge_pool = self._rank_judges(request, generator_ids)
        # `exclude_models` keeps the generators out of the judge's *fallback
        # chain* too. Without it a rate-limited judge could fail over onto one
        # of the generators, and a model would end up grading its own answer.
        excluded = sorted(generator_ids)

        rendered = "\n\n".join(
            f"Candidate {i + 1} (model {c.model_used}):\n{c.content}"
            for i, c in enumerate(candidates)
        )
        judge_request = LLMRequest(
            messages=[
                ChatMessage(
                    role="system",
                    content=(
                        "You are the Reviewer/Validator agent. Compare the candidate "
                        "answers below, which were produced independently by different "
                        "models from the same evidence. Identify disagreements, discard "
                        "unsupported claims, and synthesise the single best answer. "
                        "Preserve citation markers exactly. Return only the synthesised "
                        "answer."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=f"{request.messages[-1].content}\n\n{rendered}",
                ),
            ],
            task_type=TaskType.VALIDATION,
            latency_class=request.latency_class,
            max_output_tokens=request.max_output_tokens,
            model_override=judge_pool[0] if judge_pool else None,
            exclude_models=excluded,
            require_free=request.require_free,
            purpose="cross_check_judge",
        )
        try:
            judge = self.gateway.complete(
                judge_request,
                tenant_id=tenant_id,
                principal_id=principal_id,
                run_id=run_id,
            )
        except Exception as exc:
            # Every independent model was unavailable (rate limits are routine on
            # a free tier). Returning the parallel result is far better than
            # failing the request -- but the degradation is stated explicitly
            # rather than passed off as a completed cross-check.
            log.warning(
                "multimodel.adjudication_unavailable",
                error=str(exc)[:200],
                excluded=excluded,
                candidates=len(candidates),
            )
            return MultiModelResult(
                pattern=ExecutionPattern.COLLABORATIVE.value,
                responses=candidates,
                consensus=candidates[0].content,
                agreement_score=score,
                validator_verdict=(
                    f"DEGRADED: {len(candidates)} independent models answered with "
                    f"{score:.0%} lexical agreement, but no independent adjudicator was "
                    f"available, so the highest-ranked answer is returned unadjudicated."
                ),
            )

        if judge.model_used in generator_ids:  # pragma: no cover - defensive
            raise RuntimeError(
                f"Collaborative adjudication fell back onto a generator "
                f"({judge.model_used}); independence cannot be guaranteed."
            )

        verdict = (
            f"{len(candidates)} independent models answered with "
            f"{score:.0%} lexical agreement; {judge.model_used} adjudicated and "
            f"synthesised the final answer."
        )
        return MultiModelResult(
            pattern=ExecutionPattern.COLLABORATIVE.value,
            responses=[*candidates, judge],
            consensus=judge.content,
            agreement_score=score,
            validator_verdict=verdict,
        )

    # --- Helpers ------------------------------------------------------------
    def _viable(self, model_ids: Sequence[str], request: LLMRequest) -> list[str]:
        """Drop models that cannot emit content within this request's budget.

        ``model_override`` bypasses the router's constraint checks, so any model
        this class pins explicitly (the sequential refiner, the collaborative
        judge) has to be filtered here instead -- otherwise a reasoning model
        with a high floor gets pinned and returns nothing.
        """
        from nexus.gateway import catalog

        budget = self.gateway.settings.clamp_output_tokens(request.max_output_tokens)
        viable: list[str] = []
        for model_id in model_ids:
            spec = catalog.get_model(model_id)
            if spec is None or spec.min_viable_output_tokens > budget:
                continue
            if request.require_free and not spec.is_free:
                continue
            viable.append(model_id)
        return viable

    def _rank_judges(self, request: LLMRequest, generator_ids: set[str]) -> list[str]:
        """Candidate adjudicators, best first, excluding the generators.

        Independence is the whole point of a cross-check, so this never falls
        back to an unconstrained router pick: letting the router choose freely
        can return one of the generators, which would have a model grade its own
        answer. A *different provider* is preferred over merely a different
        model, since two sizes of one family share failure modes.
        """
        from nexus.gateway import catalog
        from nexus.gateway.mock import estimate_tokens

        max_tokens = self.gateway.settings.clamp_output_tokens(request.max_output_tokens)
        probe = request.model_copy(
            update={
                "model_override": None,
                "task_type": TaskType.VALIDATION,
                "purpose": "judge_selection",
            }
        )
        decision = self.gateway.router.route(
            probe,
            prompt_tokens=estimate_tokens(request.prompt_text()),
            max_output_tokens=max_tokens,
        )

        generator_providers = {
            spec.provider
            for spec in (catalog.get_model(m) for m in generator_ids)
            if spec is not None
        }
        ordered = [m for m in decision.candidates_considered if m not in generator_ids]
        different_provider = [
            m
            for m in ordered
            if (spec := catalog.get_model(m)) and spec.provider not in generator_providers
        ]
        return different_provider or ordered

    def _pick_models(self, request: LLMRequest, fanout: int) -> list[str]:
        """Provider-diverse model shortlist for a fan-out."""
        from nexus.gateway.mock import estimate_tokens

        max_tokens = self.gateway.settings.clamp_output_tokens(request.max_output_tokens)
        return self.gateway.router.rank(
            request.model_copy(update={"model_override": None}),
            prompt_tokens=estimate_tokens(request.prompt_text()),
            max_output_tokens=max_tokens,
            limit=max(1, fanout),
        )

    def _fan_out(
        self,
        request: LLMRequest,
        models: list[str],
        tenant_id: str,
        principal_id: str | None,
        run_id: str | None,
    ) -> list[LLMResponse]:
        """Run one request per model concurrently, preserving ``models`` order.

        Failures are tolerated: a pattern that gets *some* answers is more useful
        than one that fails because a single provider rate-limited us. The trace
        context is propagated into worker threads explicitly, since
        ``contextvars`` do not cross a ``ThreadPoolExecutor`` boundary by default.
        """
        parent: TraceContext | None = current_trace()

        def run_one(model_id: str) -> LLMResponse | None:
            scoped = request.model_copy(
                update={"model_override": model_id, "purpose": f"{request.purpose}_fanout"}
            )
            try:
                if parent is not None:
                    with trace_scope(parent):
                        return self.gateway.complete(
                            scoped,
                            tenant_id=tenant_id,
                            principal_id=principal_id,
                            run_id=run_id,
                        )
                return self.gateway.complete(
                    scoped, tenant_id=tenant_id, principal_id=principal_id, run_id=run_id
                )
            except Exception as exc:
                log.warning("multimodel.member_failed", model=model_id, error=str(exc)[:200])
                return None

        if len(models) == 1:
            single = run_one(models[0])
            return [single] if single else []

        workers = min(MAX_PARALLEL_WORKERS, len(models))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nexus-fanout") as pool:
            results = list(pool.map(run_one, models))
        return [r for r in results if r is not None]

    @staticmethod
    def _sum_usage(responses: list[LLMResponse]) -> TokenUsage:
        total = TokenUsage.zero()
        for response in responses:
            total = total + response.usage
        return total
