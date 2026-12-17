"""Model gateway: routing, budget guards, metering, cache and execution patterns."""

from __future__ import annotations

import pytest

from nexus.errors import BudgetExceededError, ModelNotAvailableError
from nexus.gateway import catalog
from nexus.gateway.cache import ResponseCache, cache_key
from nexus.gateway.mock import MOCK_PROVIDER, estimate_tokens
from nexus.gateway.openrouter import CircuitBreaker
from nexus.gateway.orchestrator import agreement_score
from nexus.gateway.router import ModelRouter
from nexus.persistence.repositories import UsageLedger
from nexus.prompting import build_specialist_prompt, specialist_system
from nexus.schemas.common import ExecutionPattern, LatencyClass, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest

TENANT = "acme-engineering"


def make_request(**overrides) -> LLMRequest:
    payload = {
        "messages": [ChatMessage(role="user", content="Summarise the drift limits.")],
        "task_type": TaskType.REASONING,
        "purpose": "test",
    }
    payload.update(overrides)
    return LLMRequest(**payload)


# --- Catalog ----------------------------------------------------------------


class TestCatalog:
    def test_every_model_has_a_price_card(self) -> None:
        for spec in catalog.ALL_MODELS:
            assert spec.prompt_usd_per_mtok >= 0
            assert spec.completion_usd_per_mtok >= 0
            assert spec.context_window > 0
            assert 1 <= spec.quality <= 10

    def test_free_models_cost_exactly_zero(self) -> None:
        for spec in catalog.list_models(free_only=True):
            assert spec.is_free
            assert spec.estimate_cost_usd(10_000, 10_000) == 0.0

    def test_cost_estimate_uses_per_million_token_pricing(self) -> None:
        spec = catalog.require_model("upstage/solar-mini-4-5")
        # 1M prompt @ $0.01 + 1M completion @ $0.04
        assert spec.estimate_cost_usd(1_000_000, 1_000_000) == pytest.approx(0.05)
        assert spec.estimate_cost_usd(500_000, 0) == pytest.approx(0.005)

    def test_unknown_model_raises(self) -> None:
        with pytest.raises(ModelNotAvailableError):
            catalog.require_model("nope/does-not-exist")

    def test_fallback_chain_excludes_primary_and_prefers_other_providers(self) -> None:
        primary = "google/gemma-4-31b-it:free"
        chain = catalog.fallback_chain(primary)
        assert primary not in chain
        assert chain, "a fallback chain must not be empty"
        assert catalog.require_model(chain[0]).provider != "google"

    def test_free_only_fallback_chain_is_all_free(self) -> None:
        chain = catalog.fallback_chain("google/gemma-4-31b-it:free", free_only=True)
        assert all(catalog.require_model(m).is_free for m in chain)

    def test_catalog_spans_many_providers(self) -> None:
        """Provider diversity is what makes a cross-check independent."""
        providers = {m.provider for m in catalog.ALL_MODELS}
        assert len(providers) >= 6
        assert len({m.provider for m in catalog.list_models(free_only=True)}) >= 4


# --- Router -----------------------------------------------------------------


class TestRouter:
    @pytest.fixture
    def router(self) -> ModelRouter:
        return ModelRouter()

    def test_routing_is_deterministic(self, router: ModelRouter) -> None:
        kwargs = {"prompt_tokens": 400, "max_output_tokens": 256}
        first = router.route(make_request(), **kwargs)
        second = router.route(make_request(), **kwargs)
        assert first.selected_model == second.selected_model
        assert first.score == second.score

    def test_cheap_task_routes_to_a_fast_cheap_model(self, router: ModelRouter) -> None:
        decision = router.route(
            make_request(task_type=TaskType.CLASSIFICATION, latency_class=LatencyClass.REALTIME),
            prompt_tokens=120,
            max_output_tokens=64,
        )
        spec = catalog.require_model(decision.selected_model)
        assert spec.latency_class is LatencyClass.REALTIME
        assert catalog.blended_price(spec) <= 0.05

    def test_reasoning_task_prefers_a_high_quality_model(self, router: ModelRouter) -> None:
        decision = router.route(
            make_request(task_type=TaskType.REASONING),
            prompt_tokens=800,
            max_output_tokens=256,
        )
        assert catalog.require_model(decision.selected_model).quality >= 7

    def test_free_only_mode_rejects_every_paid_model(self, router: ModelRouter) -> None:
        decision = router.route(
            make_request(require_free=True), prompt_tokens=400, max_output_tokens=256
        )
        assert catalog.require_model(decision.selected_model).is_free
        paid_rejections = {
            model_id: reason
            for model_id, reason in decision.rejected.items()
            if (spec := catalog.get_model(model_id)) and not spec.is_free
        }
        # Every paid model must be rejected, and specifically for being paid.
        assert len(paid_rejections) == len(catalog.LOW_COST_MODELS)
        assert all("free-only" in reason for reason in paid_rejections.values())

    def test_cost_ceiling_rejects_models_whose_worst_case_exceeds_it(
        self, router: ModelRouter
    ) -> None:
        decision = router.route(
            make_request(task_type=TaskType.REASONING),
            # Large enough that paid per-token pricing breaches the ceiling,
            # small enough that the free tier's context windows still fit.
            prompt_tokens=20_000,
            max_output_tokens=512,
            max_cost_usd=0.0001,
        )
        assert catalog.require_model(decision.selected_model).is_free
        assert any("exceeds ceiling" in r for r in decision.rejected.values())

    def test_context_window_is_a_hard_constraint(self, router: ModelRouter) -> None:
        decision = router.route(
            make_request(), prompt_tokens=200_000, max_output_tokens=512
        )
        spec = catalog.require_model(decision.selected_model)
        assert spec.context_window >= 200_512
        assert any("context window" in r for r in decision.rejected.values())

    def test_impossible_constraints_raise_rather_than_guess(self, router: ModelRouter) -> None:
        with pytest.raises(ModelNotAvailableError):
            router.route(
                make_request(require_free=True),
                prompt_tokens=5_000_000,
                max_output_tokens=512,
            )

    def test_model_override_bypasses_scoring(self, router: ModelRouter) -> None:
        decision = router.route(
            make_request(model_override="openai/gpt-4o-mini"),
            prompt_tokens=100,
            max_output_tokens=64,
        )
        assert decision.selected_model == "openai/gpt-4o-mini"
        assert decision.pattern == "override"

    def test_decision_explains_itself(self, router: ModelRouter) -> None:
        decision = router.route(make_request(), prompt_tokens=400, max_output_tokens=256)
        assert decision.rationale
        assert decision.selected_model in decision.candidates_considered
        assert decision.fallback_chain

    def test_rank_returns_provider_diverse_models(self, router: ModelRouter) -> None:
        models = router.rank(make_request(), prompt_tokens=400, max_output_tokens=256, limit=3)
        providers = [catalog.require_model(m).provider for m in models]
        assert len(models) == 3
        assert len(set(providers)) == 3, "fan-out must use distinct providers"


# --- Budget guard -----------------------------------------------------------


class TestBudgetGuard:
    def test_free_models_are_never_blocked(self, gateway) -> None:
        spec = catalog.require_model("google/gemma-4-31b-it:free")
        verdict = gateway.budget.check(
            tenant_id=TENANT, spec=spec, prompt_tokens=50_000, max_output_tokens=512
        )
        assert verdict.allowed

    def test_per_request_ceiling_is_enforced(self, gateway) -> None:
        spec = catalog.require_model("openai/gpt-4o-mini")
        with pytest.raises(BudgetExceededError) as exc:
            gateway.budget.check(
                tenant_id=TENANT,
                spec=spec,
                prompt_tokens=2_000_000,
                max_output_tokens=512,
            )
        assert exc.value.details["guard"] == "per_request"

    def test_tenant_ceiling_is_enforced_from_the_ledger(self, gateway, db) -> None:
        from nexus.schemas.llm import TokenUsage

        # Globex has a $0.10 budget; record $0.0999 of spend against it.
        UsageLedger(db).record(
            tenant_id="globex-construction",
            model_id="openai/gpt-4o-mini",
            usage=TokenUsage(total_tokens=10, estimated_cost_usd=0.0999),
            source="live",
            latency_ms=1.0,
        )
        spec = catalog.require_model("openai/gpt-4o-mini")
        with pytest.raises(BudgetExceededError) as exc:
            gateway.budget.check(
                tenant_id="globex-construction",
                spec=spec,
                prompt_tokens=20_000,
                max_output_tokens=512,
            )
        assert exc.value.details["guard"] == "tenant"

    def test_global_ceiling_is_enforced(self, gateway, db) -> None:
        from nexus.schemas.llm import TokenUsage

        UsageLedger(db).record(
            tenant_id=TENANT,
            model_id="openai/gpt-4o-mini",
            usage=TokenUsage(total_tokens=1, estimated_cost_usd=0.999),
            source="live",
            latency_ms=1.0,
        )
        # Raise the tenant ceiling so the *global* guard is the one that trips.
        gateway.budget.default_tenant_budget_usd = 10.0
        gateway.budget.tenants.upsert(
            gateway.budget.tenants.get(TENANT).model_copy(update={"budget_usd": 10.0})
        )
        spec = catalog.require_model("openai/gpt-4o-mini")
        with pytest.raises(BudgetExceededError) as exc:
            gateway.budget.check(
                tenant_id=TENANT, spec=spec, prompt_tokens=20_000, max_output_tokens=512
            )
        assert exc.value.details["guard"] == "global"
        gateway.budget.tenants.upsert(
            gateway.budget.tenants.get(TENANT).model_copy(update={"budget_usd": 0.25})
        )

    def test_request_ceiling_is_the_tightest_of_all_limits(self, gateway) -> None:
        ceiling = gateway.budget.request_ceiling("globex-construction")
        assert ceiling <= gateway.budget.max_cost_per_request_usd
        assert ceiling <= gateway.budget.tenant_budget("globex-construction")


# --- Mock provider / determinism -------------------------------------------


class TestMockProvider:
    def test_identical_prompts_give_identical_output(self) -> None:
        kwargs = {
            "model_id": "google/gemma-4-31b-it:free",
            "messages": [ChatMessage(role="user", content="What drift limit applies?")],
            "max_output_tokens": 256,
            "purpose": "specialist:engineering_specialist",
        }
        assert MOCK_PROVIDER.complete(**kwargs) == MOCK_PROVIDER.complete(**kwargs)

    def test_different_models_give_different_wording(self) -> None:
        messages = [
            ChatMessage(role="system", content=specialist_system("engineering_specialist", "eng")),
            ChatMessage(
                role="user",
                content=build_specialist_prompt(
                    question="What applies?",
                    context_entries=[
                        {"doc_id": "A", "section": "1", "version": "v1", "text": "Alpha rule applies here."},
                        {"doc_id": "B", "section": "2", "version": "v2", "text": "Beta rule applies there."},
                    ],
                ),
            ),
        ]
        a = MOCK_PROVIDER.complete(
            model_id="google/gemma-4-31b-it:free",
            messages=messages,
            max_output_tokens=256,
            purpose="specialist:engineering_specialist",
        )["content"]
        b = MOCK_PROVIDER.complete(
            model_id="recursive/flint-v1.1:free",
            messages=messages,
            max_output_tokens=256,
            purpose="specialist:engineering_specialist",
        )["content"]
        assert a != b, "model-differentiated output is what makes agreement non-trivial"

    def test_specialist_answers_cite_the_supplied_evidence(self) -> None:
        content = MOCK_PROVIDER.complete(
            model_id="google/gemma-4-31b-it:free",
            messages=[
                ChatMessage(
                    role="user",
                    content=build_specialist_prompt(
                        question="What is required?",
                        context_entries=[
                            {
                                "doc_id": "ARCH-001",
                                "section": "3.1",
                                "version": "v3.1",
                                "text": "Buildings taller than 20 m shall employ a dual lateral system.",
                            }
                        ],
                    ),
                )
            ],
            max_output_tokens=256,
            purpose="specialist:engineering_specialist",
        )["content"]
        assert "[1]" in content
        assert "dual lateral system" in content

    def test_specialist_refuses_without_evidence(self) -> None:
        content = MOCK_PROVIDER.complete(
            model_id="google/gemma-4-31b-it:free",
            messages=[
                ChatMessage(
                    role="user",
                    content=build_specialist_prompt(question="What is required?", context_entries=[]),
                )
            ],
            max_output_tokens=256,
            purpose="specialist:engineering_specialist",
        )["content"]
        assert "could not answer" in content.lower()
        assert "[1]" not in content

    def test_output_honours_the_token_ceiling(self) -> None:
        result = MOCK_PROVIDER.complete(
            model_id="google/gemma-4-31b-it:free",
            messages=[
                ChatMessage(
                    role="user",
                    content=build_specialist_prompt(
                        question="q",
                        context_entries=[
                            {"doc_id": f"D{i}", "section": "s", "version": "v1", "text": "x " * 200}
                            for i in range(4)
                        ],
                    ),
                )
            ],
            max_output_tokens=16,
            purpose="specialist:engineering_specialist",
        )
        assert len(result["content"]) <= 16 * 4

    def test_token_estimator_is_monotonic(self) -> None:
        assert estimate_tokens("") == 0
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("a" * 400) > estimate_tokens("a" * 40)


# --- Cache ------------------------------------------------------------------


class TestResponseCache:
    def test_key_depends_on_every_response_affecting_parameter(self) -> None:
        base = {
            "model_id": "m",
            "messages": [ChatMessage(role="user", content="hi")],
            "temperature": 0.0,
            "max_output_tokens": 128,
            "json_mode": False,
        }
        key = cache_key(**base)
        assert key == cache_key(**base)
        assert key != cache_key(**{**base, "model_id": "other"})
        assert key != cache_key(**{**base, "temperature": 0.7})
        assert key != cache_key(**{**base, "max_output_tokens": 256})
        assert key != cache_key(**{**base, "json_mode": True})
        assert key != cache_key(
            **{**base, "messages": [ChatMessage(role="user", content="bye")]}
        )

    def test_roundtrip_and_persistence(self, tmp_path) -> None:
        path = tmp_path / "cache.json"
        cache = ResponseCache(path, enabled=True)
        cache.put("k1", content="hello", model_id="m", usage={"total_tokens": 3})
        assert cache.get("k1")["content"] == "hello"
        # A fresh instance must read what the first one wrote.
        assert ResponseCache(path, enabled=True).get("k1")["content"] == "hello"

    def test_disabled_cache_never_stores_or_returns(self, tmp_path) -> None:
        cache = ResponseCache(tmp_path / "off.json", enabled=False)
        cache.put("k", content="x", model_id="m", usage={})
        assert cache.get("k") is None

    def test_corrupt_cache_file_degrades_to_empty(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        assert ResponseCache(path, enabled=True).stats()["entries"] == 0


# --- Circuit breaker --------------------------------------------------------


class TestCircuitBreaker:
    def test_opens_after_threshold_consecutive_failures(self) -> None:
        breaker = CircuitBreaker(threshold=3, cooldown_s=60)
        assert not breaker.is_open("m")
        for _ in range(3):
            breaker.record_failure("m")
        assert breaker.is_open("m")

    def test_success_resets_the_failure_count(self) -> None:
        breaker = CircuitBreaker(threshold=3, cooldown_s=60)
        breaker.record_failure("m")
        breaker.record_failure("m")
        breaker.record_success("m")
        breaker.record_failure("m")
        assert not breaker.is_open("m")

    def test_cooldown_expiry_half_opens_the_circuit(self) -> None:
        breaker = CircuitBreaker(threshold=1, cooldown_s=0.0)
        breaker.record_failure("m")
        assert not breaker.is_open("m"), "a zero cooldown must allow a retry"

    def test_breakers_are_isolated_per_model(self) -> None:
        breaker = CircuitBreaker(threshold=1, cooldown_s=60)
        breaker.record_failure("a")
        assert breaker.is_open("a")
        assert not breaker.is_open("b")


# --- Completion + metering --------------------------------------------------


class TestGatewayCompletion:
    def test_mock_completion_is_free_and_fully_attributed(self, gateway) -> None:
        response = gateway.complete(make_request(), tenant_id=TENANT, run_id="run_x")
        assert response.source == "mock"
        assert response.usage.estimated_cost_usd == 0.0
        assert response.usage.total_tokens > 0
        assert response.model_used in {m.model_id for m in catalog.ALL_MODELS}
        assert response.routing.rationale

    def test_every_call_is_written_to_the_ledger(self, gateway, db) -> None:
        gateway.complete(make_request(purpose="planner"), tenant_id=TENANT)
        gateway.complete(make_request(purpose="validator"), tenant_id=TENANT)
        summary = UsageLedger(db).summary(TENANT)
        assert summary["calls"] == 2
        assert summary["total_tokens"] > 0
        assert summary["cost_usd"] == 0.0
        assert summary["by_source"]["mock"]["calls"] == 2

    def test_shadow_cost_is_recorded_even_when_nothing_is_billed(self, gateway) -> None:
        response = gateway.complete(
            make_request(model_override="openai/gpt-4o-mini"), tenant_id=TENANT
        )
        assert response.usage.estimated_cost_usd == 0.0
        assert response.usage.shadow_cost_usd > 0.0

    def test_output_tokens_are_clamped_to_the_hard_cap(self, gateway) -> None:
        response = gateway.complete(
            make_request(max_output_tokens=99_999), tenant_id=TENANT
        )
        assert response.usage.completion_tokens <= gateway.settings.max_output_tokens_hard_cap

    def test_cache_hit_is_free_and_labelled(self, db, settings, tmp_path) -> None:
        from nexus.gateway.service import ModelGateway

        cached = ModelGateway(
            settings=settings,
            db=db,
            cache=ResponseCache(tmp_path / "live.json", enabled=True),
        )
        request = make_request()
        first = cached.complete(request, tenant_id=TENANT)
        # Mock mode does not populate the cache, so seed it as a live call would.
        cached.cache.put(
            cache_key(
                model_id=first.model_used,
                messages=request.messages,
                temperature=request.temperature,
                max_output_tokens=settings.default_max_output_tokens,
                json_mode=request.json_mode,
            ),
            content="cached answer",
            model_id=first.model_used,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        second = cached.complete(request, tenant_id=TENANT)
        assert second.source == "cache"
        assert second.content == "cached answer"
        assert second.usage.estimated_cost_usd == 0.0

    def test_status_reports_mode_and_budget(self, gateway) -> None:
        status = gateway.status()
        assert status["mode"] == "mock"
        assert status["budget"]["global_budget_usd"] == 1.00
        assert status["catalog_size"] == len(catalog.ALL_MODELS)


# --- Execution patterns -----------------------------------------------------


class TestExecutionPatterns:
    @pytest.fixture
    def grounded_request(self) -> LLMRequest:
        return LLMRequest(
            messages=[
                ChatMessage(
                    role="system",
                    content=specialist_system("engineering_specialist", "engineering"),
                ),
                ChatMessage(
                    role="user",
                    content=build_specialist_prompt(
                        question="What lateral system is required above 20 m?",
                        context_entries=[
                            {
                                "doc_id": "ARCH-001",
                                "section": "3.1",
                                "version": "v3.1",
                                "text": "Buildings taller than 20 m shall employ a dual lateral system.",
                            },
                            {
                                "doc_id": "ENG-014",
                                "section": "2.1",
                                "version": "v2.0",
                                "text": "Design wind pressure shall be computed per ASCE 7-22 Chapter 27.",
                            },
                        ],
                    ),
                ),
            ],
            task_type=TaskType.REASONING,
            purpose="specialist:engineering_specialist",
        )

    def test_independent_uses_exactly_one_model(self, orchestrator, grounded_request) -> None:
        result = orchestrator.execute(
            grounded_request, pattern=ExecutionPattern.INDEPENDENT, tenant_id=TENANT
        )
        assert len(result.responses) == 1
        assert result.agreement_score == 1.0
        assert result.consensus == result.responses[0].content

    def test_parallel_fans_out_to_distinct_models(self, orchestrator, grounded_request) -> None:
        result = orchestrator.execute(
            grounded_request, pattern=ExecutionPattern.PARALLEL, tenant_id=TENANT, fanout=3
        )
        models = [r.model_used for r in result.responses]
        assert len(models) == 3
        assert len(set(models)) == 3
        assert 0.0 < result.agreement_score < 1.0

    def test_sequential_refines_with_a_second_model(self, orchestrator, grounded_request) -> None:
        result = orchestrator.execute(
            grounded_request, pattern=ExecutionPattern.SEQUENTIAL, tenant_id=TENANT
        )
        assert len(result.responses) == 2
        assert result.responses[0].model_used != result.responses[1].model_used
        assert result.consensus == result.responses[-1].content

    def test_collaborative_adds_an_independent_adjudicator(
        self, orchestrator, grounded_request
    ) -> None:
        result = orchestrator.execute(
            grounded_request,
            pattern=ExecutionPattern.COLLABORATIVE,
            tenant_id=TENANT,
            fanout=2,
        )
        assert len(result.responses) >= 3
        judge = result.responses[-1]
        generators = {r.model_used for r in result.responses[:-1]}
        assert judge.model_used not in generators, "the judge must not be a generator"
        assert result.validator_verdict

    def test_aggregate_usage_sums_every_member(self, orchestrator, grounded_request) -> None:
        result = orchestrator.execute(
            grounded_request, pattern=ExecutionPattern.PARALLEL, tenant_id=TENANT, fanout=2
        )
        assert result.aggregate_usage.total_tokens == sum(
            r.usage.total_tokens for r in result.responses
        )

    def test_free_only_patterns_stay_free(self, orchestrator, grounded_request) -> None:
        result = orchestrator.execute(
            grounded_request.model_copy(update={"require_free": True}),
            pattern=ExecutionPattern.PARALLEL,
            tenant_id=TENANT,
            fanout=3,
        )
        assert all(catalog.require_model(r.model_used).is_free for r in result.responses)
        assert result.aggregate_usage.shadow_cost_usd == 0.0


class TestAgreementScore:
    def test_identical_texts_agree_completely(self) -> None:
        assert agreement_score(["the beam carries load", "the beam carries load"]) == 1.0

    def test_unrelated_texts_do_not_agree(self) -> None:
        assert agreement_score(["concrete shear walls", "zoning hearing deadline"]) < 0.2

    def test_single_text_is_trivially_consistent(self) -> None:
        assert agreement_score(["only one"]) == 1.0

    def test_empty_input_scores_zero(self) -> None:
        assert agreement_score([]) == 0.0

    def test_citation_markers_do_not_inflate_agreement(self) -> None:
        with_markers = agreement_score(["alpha rule [1]", "beta rule [1]"])
        without = agreement_score(["alpha rule", "beta rule"])
        assert with_markers == without
