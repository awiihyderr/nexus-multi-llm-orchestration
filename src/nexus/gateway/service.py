"""The model gateway: one entry point for every LLM call in the system.

Call path for :meth:`ModelGateway.complete`::

    clamp tokens -> estimate prompt -> route (cost ceiling as a constraint)
      -> for each model in [selected, *fallback_chain]:
           cache hit?           -> return (source="cache",  billable $0.00)
           MOCK_LLM=true?       -> mock provider (source="mock", billable $0.00)
           budget guard (hard)  -> OpenRouter call -> cache store
           transient failure    -> fall through to next model, mark fallback
      -> record usage in the ledger -> emit metrics -> return LLMResponse

Everything a caller needs for auditing comes back on the response: which model
answered, why the router chose it, how many tokens, what it cost (billable and
shadow), how long it took, and whether a fallback was used.
"""

from __future__ import annotations

import time
from typing import Any

from nexus.config import Settings, get_settings
from nexus.errors import (
    BudgetExceededError,
    CircuitOpenError,
    UpstreamLLMError,
    UpstreamTransientError,
)
from nexus.gateway import catalog
from nexus.gateway.budget import BudgetGuard
from nexus.gateway.cache import ResponseCache, cache_key
from nexus.gateway.mock import MOCK_PROVIDER, estimate_tokens
from nexus.gateway.openrouter import OpenRouterClient
from nexus.gateway.router import ModelRouter
from nexus.observability import get_logger, span
from nexus.observability.metrics import METRICS
from nexus.observability.tracing import current_trace
from nexus.persistence.db import Database, get_database
from nexus.persistence.repositories import TenantRepository, UsageLedger
from nexus.schemas.llm import LLMRequest, LLMResponse, ModelSpec, RoutingDecision, TokenUsage

log = get_logger(__name__)


class ModelGateway:
    """Model-agnostic completion facade with metering and budget enforcement."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db: Database | None = None,
        client: OpenRouterClient | None = None,
        cache: ResponseCache | None = None,
        router: ModelRouter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or get_database()
        self.ledger = UsageLedger(self.db)
        self.tenants = TenantRepository(self.db)
        self.router = router or ModelRouter()
        self.cache = cache or ResponseCache(
            self.settings.resolve_path(self.settings.llm_cache_path),
            enabled=self.settings.llm_cache_enabled,
        )
        self.budget = BudgetGuard(
            self.ledger,
            self.tenants,
            global_budget_usd=self.settings.global_budget_usd,
            max_cost_per_request_usd=self.settings.max_cost_per_request_usd,
            default_tenant_budget_usd=self.settings.default_tenant_budget_usd,
        )
        self.client = client or OpenRouterClient(
            api_key=self.settings.openrouter_api_key,
            base_url=self.settings.openrouter_base_url,
            app_title=self.settings.openrouter_app_title,
            referer=self.settings.openrouter_referer,
            timeout_s=self.settings.request_timeout_s,
            max_retries=self.settings.max_retries,
        )

    # --- Public API ---------------------------------------------------------
    def complete(
        self,
        request: LLMRequest,
        *,
        tenant_id: str,
        principal_id: str | None = None,
        run_id: str | None = None,
    ) -> LLMResponse:
        """Execute one completion end to end.

        Args:
            request: normalised, provider-agnostic completion request.
            tenant_id: owning tenant -- scopes the ledger and the budget guard.
            principal_id: authenticated caller, recorded for attribution.
            run_id: agent run this call belongs to, for per-run cost rollups.

        Returns:
            A fully-populated :class:`LLMResponse`.

        Raises:
            BudgetExceededError: a hard spend ceiling would be breached.
            ModelNotAvailableError: no catalog model satisfies the constraints.
            UpstreamLLMError: every candidate model failed.
        """
        max_tokens = self.settings.clamp_output_tokens(request.max_output_tokens)
        prompt_text = request.prompt_text()
        prompt_tokens_est = estimate_tokens(prompt_text)

        with span(
            "llm.complete",
            purpose=request.purpose,
            task_type=request.task_type.value,
            max_output_tokens=max_tokens,
        ) as root_span:
            ceiling = self.budget.request_ceiling(tenant_id)
            decision = self.router.route(
                request,
                prompt_tokens=prompt_tokens_est,
                max_output_tokens=max_tokens,
                max_cost_usd=None if self.settings.mock_llm else ceiling,
            )

            attempt_chain = [decision.selected_model, *decision.fallback_chain]
            errors: dict[str, str] = {}

            for index, model_id in enumerate(attempt_chain):
                spec = catalog.get_model(model_id)
                if spec is None:
                    errors[model_id] = "not in catalog"
                    continue
                try:
                    response = self._attempt(
                        spec=spec,
                        request=request,
                        decision=decision,
                        max_tokens=max_tokens,
                        prompt_tokens_est=prompt_tokens_est,
                        tenant_id=tenant_id,
                        fallback_used=index > 0,
                    )
                except BudgetExceededError:
                    # Hard stop: never silently downgrade a budget denial.
                    raise
                except (UpstreamTransientError, CircuitOpenError) as exc:
                    errors[model_id] = f"{type(exc).__name__}: {exc}"
                    log.warning("gateway.failover", from_model=model_id, error=str(exc)[:200])
                    continue
                except UpstreamLLMError as exc:
                    errors[model_id] = f"{type(exc).__name__}: {exc}"
                    log.warning("gateway.model_error", model=model_id, error=str(exc)[:200])
                    continue

                self._meter(
                    response=response,
                    tenant_id=tenant_id,
                    principal_id=principal_id,
                    run_id=run_id,
                    purpose=request.purpose,
                )
                root_span.attributes.update(
                    {
                        "model": response.model_used,
                        "source": response.source,
                        "total_tokens": response.usage.total_tokens,
                        "cost_usd": response.usage.estimated_cost_usd,
                        "fallback_used": response.fallback_used,
                    }
                )
                return response

            raise UpstreamLLMError(
                "All candidate models failed",
                attempted=attempt_chain,
                errors=errors,
            )

    # --- One model attempt --------------------------------------------------
    def _attempt(
        self,
        *,
        spec: ModelSpec,
        request: LLMRequest,
        decision: RoutingDecision,
        max_tokens: int,
        prompt_tokens_est: int,
        tenant_id: str,
        fallback_used: bool,
    ) -> LLMResponse:
        """Try one model: cache, then mock-or-live, with the budget guard inline."""
        key = cache_key(
            model_id=spec.model_id,
            messages=request.messages,
            temperature=request.temperature,
            max_output_tokens=max_tokens,
            json_mode=request.json_mode,
        )

        # 1. Cache -- provably free, so it precedes every guard.
        cached = self.cache.get(key)
        if cached is not None:
            usage = self._usage_from(spec, cached["usage"], billable=False)
            return self._build_response(
                content=cached["content"],
                spec=spec,
                decision=decision,
                usage=usage,
                latency_ms=0.0,
                source="cache",
                finish_reason=cached.get("finish_reason", "stop"),
                fallback_used=fallback_used,
            )

        # 2. Offline deterministic mode -- also free.
        if self.settings.mock_llm:
            started = time.perf_counter()
            result = MOCK_PROVIDER.complete(
                model_id=spec.model_id,
                messages=request.messages,
                max_output_tokens=max_tokens,
                purpose=request.purpose,
                json_mode=request.json_mode,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            usage = self._usage_from(spec, result["usage"], billable=False)
            return self._build_response(
                content=result["content"],
                spec=spec,
                decision=decision,
                usage=usage,
                latency_ms=latency_ms,
                source="mock",
                finish_reason=result["finish_reason"],
                fallback_used=fallback_used,
            )

        # 3. Live call -- budget guard first, then egress.
        self.budget.check(
            tenant_id=tenant_id,
            spec=spec,
            prompt_tokens=prompt_tokens_est,
            max_output_tokens=max_tokens,
            billable=not spec.is_free,
        )
        with span("llm.upstream", model=spec.model_id, provider=spec.provider):
            result = self.client.chat_completion(
                model_id=spec.model_id,
                messages=request.messages,
                max_output_tokens=max_tokens,
                temperature=request.temperature,
                json_mode=request.json_mode,
            )
        usage = self._usage_from(spec, result["usage"], billable=not spec.is_free)
        self.cache.put(
            key,
            content=result["content"],
            model_id=spec.model_id,
            usage=result["usage"],
            finish_reason=result["finish_reason"],
            latency_ms=result.get("latency_ms", 0.0),
        )
        return self._build_response(
            content=result["content"],
            spec=spec,
            decision=decision,
            usage=usage,
            latency_ms=result.get("latency_ms", 0.0),
            source="live",
            finish_reason=result["finish_reason"],
            attempts=result.get("attempts", 1),
            fallback_used=fallback_used,
            raw=result.get("raw", {}),
        )

    # --- Helpers ------------------------------------------------------------
    @staticmethod
    def _usage_from(
        spec: ModelSpec, raw_usage: dict[str, Any], *, billable: bool
    ) -> TokenUsage:
        """Build a :class:`TokenUsage` with billable and shadow cost split out.

        ``billable=False`` (mock, cache, free-tier models) still records the
        shadow cost, so offline development remains cost-aware.
        """
        prompt = int(raw_usage.get("prompt_tokens", 0) or 0)
        completion = int(raw_usage.get("completion_tokens", 0) or 0)
        total = int(raw_usage.get("total_tokens", 0) or 0) or (prompt + completion)
        shadow = spec.estimate_cost_usd(prompt, completion)
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            estimated_cost_usd=shadow if billable else 0.0,
            shadow_cost_usd=shadow,
        )

    @staticmethod
    def _build_response(
        *,
        content: str,
        spec: ModelSpec,
        decision: RoutingDecision,
        usage: TokenUsage,
        latency_ms: float,
        source: str,
        finish_reason: str = "stop",
        attempts: int = 1,
        fallback_used: bool = False,
        raw: dict[str, Any] | None = None,
    ) -> LLMResponse:
        effective = (
            decision
            if decision.selected_model == spec.model_id
            else decision.model_copy(
                update={
                    "selected_model": spec.model_id,
                    "rationale": (
                        f"{decision.rationale} Failed over to {spec.model_id} after the "
                        f"primary model was unavailable."
                    ),
                }
            )
        )
        return LLMResponse(
            content=content,
            model_used=spec.model_id,
            routing=effective,
            usage=usage,
            latency_ms=round(latency_ms, 3),
            source=source,  # type: ignore[arg-type]
            finish_reason=finish_reason,
            attempts=attempts,
            fallback_used=fallback_used,
            raw=raw or {},
        )

    def _meter(
        self,
        *,
        response: LLMResponse,
        tenant_id: str,
        principal_id: str | None,
        run_id: str | None,
        purpose: str,
    ) -> None:
        """Append the call to the ledger and update in-process metrics."""
        trace = current_trace()
        self.ledger.record(
            tenant_id=tenant_id,
            model_id=response.model_used,
            usage=response.usage,
            source=response.source,
            latency_ms=response.latency_ms,
            purpose=purpose,
            pattern=response.routing.pattern,
            principal_id=principal_id,
            run_id=run_id,
            trace_id=trace.trace_id if trace else None,
            request_id=trace.request_id if trace else None,
        )
        METRICS.increment("llm_calls_total", model=response.model_used, source=response.source)
        METRICS.increment("llm_tokens_total", value=response.usage.total_tokens)
        METRICS.increment("llm_cost_usd_total", value=response.usage.estimated_cost_usd)
        METRICS.observe("llm_latency_ms", response.latency_ms, model=response.model_used)
        log.info(
            "llm.call",
            model=response.model_used,
            source=response.source,
            purpose=purpose,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            cost_usd=response.usage.estimated_cost_usd,
            shadow_cost_usd=response.usage.shadow_cost_usd,
            latency_ms=response.latency_ms,
            fallback_used=response.fallback_used,
        )

    # --- Introspection ------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Gateway health/configuration view for the admin and health endpoints."""
        return {
            "mode": "mock" if self.settings.mock_llm else "live",
            "cache": self.cache.stats(),
            "budget": self.budget.snapshot(),
            "circuit_breakers": self.client.breaker.snapshot(),
            "catalog_size": len(catalog.ALL_MODELS),
            "free_models": [m.model_id for m in catalog.list_models(free_only=True)],
        }

    def close(self) -> None:
        self.client.close()
