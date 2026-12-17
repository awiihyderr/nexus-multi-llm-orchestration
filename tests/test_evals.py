"""The evaluation harness itself, plus regressions it uncovered.

Two reasons to test the harness: a scoring bug would silently flatter the
system, and the two defects the suite found (below) must not come back.
"""

from __future__ import annotations

import pytest

from evals.cases import CASES_DIR, EvalCase, load_cases
from evals.report import render_markdown
from evals.runner import EvalRunner, _dig, _matches
from nexus.agents.nodes.execution import ExecutionNodes
from nexus.gateway.mock import MOCK_PROVIDER
from nexus.mcp_layer.tools.permitting import (
    DEFAULT_JURISDICTION,
    available_topics,
    resolve_jurisdiction,
)
from nexus.prompting import build_specialist_prompt
from nexus.schemas.llm import ChatMessage

# --- Case definitions -------------------------------------------------------


class TestCaseSuite:
    def test_all_cases_load_and_validate(self) -> None:
        cases = load_cases(CASES_DIR)
        assert len(cases) >= 40
        assert len({c.case_id for c in cases}) == len(cases)

    def test_every_case_declares_the_expectation_for_its_type(self) -> None:
        field_for = {
            "routing": "routing",
            "rag": "rag",
            "tool": "tool_expect",
            "hitl": "hitl",
            "acl": "acl",
        }
        for case in load_cases(CASES_DIR):
            assert getattr(case, field_for[case.type]) is not None, case.case_id

    def test_every_suite_is_represented(self) -> None:
        types = {c.type for c in load_cases(CASES_DIR)}
        assert types == {"routing", "rag", "tool", "hitl", "acl"}

    def test_every_case_has_a_description_and_api_key(self) -> None:
        for case in load_cases(CASES_DIR):
            assert case.description.strip(), case.case_id
            assert case.api_key.startswith("nexus-demo-"), case.case_id

    def test_acl_suite_contains_control_cases(self) -> None:
        """Without them, a system that blocks everything would score 100%."""
        acl_cases = [c for c in load_cases(CASES_DIR) if c.type == "acl"]
        controls = [c for c in acl_cases if "control-case" in c.tags]
        assert len(controls) >= 2
        assert all(c.acl and c.acl.expect_docs for c in controls)

    def test_duplicate_case_ids_are_rejected(self, tmp_path) -> None:
        import json

        payload = {
            "cases": [
                {
                    "case_id": "dup",
                    "type": "routing",
                    "description": "d",
                    "routing": {},
                },
                {
                    "case_id": "dup",
                    "type": "routing",
                    "description": "d",
                    "routing": {},
                },
            ]
        }
        (tmp_path / "a.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_cases(tmp_path)


# --- Harness internals ------------------------------------------------------


class TestHarnessHelpers:
    def test_dig_reads_nested_paths(self) -> None:
        payload = {"a": {"b": [{"c": 7}]}}
        assert _dig(payload, "a.b.0.c") == 7
        assert _dig(payload, "a.missing") is None
        assert _dig(payload, "a.b.9.c") is None

    def test_matches_uses_float_tolerance(self) -> None:
        assert _matches(0.1 + 0.2, 0.3)
        assert _matches(35700.0, 35700)
        assert not _matches(35700.0, 35701)

    def test_matches_keeps_booleans_strict(self) -> None:
        assert _matches(True, True)
        assert not _matches(True, False)
        assert not _matches(1, False)

    def test_matches_compares_strings_exactly(self) -> None:
        assert _matches("submitted", "submitted")
        assert not _matches("submitted", "Submitted")


# --- End-to-end harness run -------------------------------------------------


class TestHarnessRun:
    @pytest.fixture
    def runner(self, api_client) -> EvalRunner:
        """``api_client`` bootstraps the shared dependency graph the runner uses."""
        return EvalRunner()

    def test_a_routing_case_runs_and_reports_metrics(self, runner: EvalRunner) -> None:
        case = next(c for c in load_cases(CASES_DIR) if c.type == "routing")
        result = runner.run_case(case)
        assert result.passed, result.failures
        assert result.metrics["selected_model"]
        assert result.cost_usd == 0.0

    def test_a_rag_case_reports_grounding_metrics(self, runner: EvalRunner) -> None:
        case = next(c for c in load_cases(CASES_DIR) if c.case_id == "rag-001-lateral-system-threshold")
        result = runner.run_case(case)
        assert result.passed, result.failures
        assert result.metrics["coverage"] >= 0.8
        assert result.metrics["document_recall"] == 1.0
        assert "ARCH-001" in result.metrics["cited_documents"]

    def test_an_acl_case_detects_no_leak(self, runner: EvalRunner) -> None:
        case = next(
            c for c in load_cases(CASES_DIR)
            if c.case_id == "acl-001-contractor-cannot-reach-rate-card"
        )
        result = runner.run_case(case)
        assert result.passed, result.failures
        assert "ENG-030" not in result.metrics["cited_documents"]

    def test_a_failing_expectation_is_reported_not_raised(self, runner: EvalRunner) -> None:
        """A case that should fail must produce a failed result, not an exception."""
        case = EvalCase.model_validate(
            {
                "case_id": "synthetic-impossible",
                "type": "rag",
                "description": "Deliberately unsatisfiable expectation.",
                "query": "What drift limit applies to a Risk Category II structure?",
                "api_key": "nexus-demo-acme-lead",
                "allow_actions": False,
                "rag": {"expect_docs": ["DOES-NOT-EXIST"], "min_citations": 99},
            }
        )
        result = runner.run_case(case)
        assert result.passed is False
        assert result.error is None, "an unmet expectation is a failure, not a crash"
        assert any("DOES-NOT-EXIST" in f for f in result.failures)

    def test_aggregate_report_is_well_formed(self, runner: EvalRunner) -> None:
        cases = [c for c in load_cases(CASES_DIR) if c.type == "routing"]
        report = runner.run_suite(cases)
        assert report["summary"]["cases_total"] == len(cases)
        assert report["execution_mode"] == "mock"
        assert report["cost"]["billable_usd_this_run"] == 0.0
        assert report["quality_metrics"]["routing_accuracy"] == 1.0

    def test_markdown_report_renders(self, runner: EvalRunner) -> None:
        cases = [c for c in load_cases(CASES_DIR) if c.type == "routing"][:2]
        markdown = render_markdown(runner.run_suite(cases))
        assert "# NEXUS evaluation report" in markdown
        assert "Routing accuracy" in markdown
        assert "## Cost ledger" in markdown


# --- Regressions found by the eval suite ------------------------------------


class TestJurisdictionResolution:
    """Regression: `city-of-austin-tx` was matched by the token "city"."""

    def test_named_county_resolves(self) -> None:
        assert resolve_jurisdiction("permit in Travis County") == "travis-county-tx"

    def test_named_city_resolves(self) -> None:
        assert resolve_jurisdiction("project in the City of Austin") == "city-of-austin-tx"

    def test_longest_alias_wins(self) -> None:
        assert resolve_jurisdiction("the city of austin requires") == "city-of-austin-tx"

    def test_unnamed_jurisdiction_falls_back_to_the_default(self) -> None:
        resolved = resolve_jurisdiction("Estimate the cost of a full permit package")
        assert resolved == DEFAULT_JURISDICTION

    def test_available_topics_are_jurisdiction_specific(self) -> None:
        travis = available_topics("travis-county-tx")
        austin = available_topics("city-of-austin-tx")
        assert "inspections" in travis
        assert "inspections" not in austin
        assert available_topics("nowhere") == []


class TestInferredToolArguments:
    """Regression: the agent could propose a lookup guaranteed to fail."""

    @pytest.fixture
    def nodes(self, agent_deps) -> ExecutionNodes:
        return ExecutionNodes(agent_deps)

    @pytest.mark.parametrize(
        "query",
        [
            "Estimate the cost and schedule for preparing a full permit package.",
            "What setbacks apply in the City of Austin?",
            "What inspections are required in Travis County?",
            "Tell me about permits.",
        ],
    )
    def test_inferred_pair_always_exists(self, nodes: ExecutionNodes, query: str) -> None:
        args = nodes._infer_arguments("lookup_building_code", {"query": query})
        assert args["topic"] in available_topics(args["jurisdiction"]), args

    def test_topic_keywords_are_honoured_when_available(self, nodes: ExecutionNodes) -> None:
        args = nodes._infer_arguments(
            "lookup_building_code", {"query": "What inspections are required in Travis County?"}
        )
        assert args == {"jurisdiction": "travis-county-tx", "topic": "inspections"}

    def test_unavailable_topic_degrades_to_an_available_one(
        self, nodes: ExecutionNodes
    ) -> None:
        # Austin has no 'inspections' entry, so the agent must not ask for it.
        args = nodes._infer_arguments(
            "lookup_building_code",
            {"query": "What inspections are required in the City of Austin?"},
        )
        assert args["jurisdiction"] == "city-of-austin-tx"
        assert args["topic"] in available_topics("city-of-austin-tx")


class TestCollaborativeSynthesis:
    """Regression: the collaborative adjudicator emitted verdict JSON, not an answer."""

    def test_judge_synthesises_a_cited_answer(self) -> None:
        prompt = build_specialist_prompt(
            question="What lateral system is required?",
            context_entries=[
                {
                    "doc_id": "ARCH-001",
                    "section": "3.1",
                    "version": "v3.1",
                    "text": "Buildings taller than 20 m shall employ a dual lateral system.",
                }
            ],
        )
        content = MOCK_PROVIDER.complete(
            model_id="google/gemma-4-26b-a4b-it:free",
            messages=[
                ChatMessage(role="system", content="You are the Reviewer/Validator agent."),
                ChatMessage(role="user", content=f"{prompt}\n\nCandidate 1 (model x):\nAnswer."),
            ],
            max_output_tokens=256,
            purpose="cross_check_judge",
        )["content"]
        assert "[1]" in content, "the synthesised answer must retain citations"
        assert not content.strip().startswith("{"), "it must not be a verdict object"

    def test_validator_still_returns_a_verdict_object(self) -> None:
        import json

        content = MOCK_PROVIDER.complete(
            model_id="recursive/flint-v1.1:free",
            messages=[
                ChatMessage(role="system", content="You are the Reviewer/Validator agent."),
                ChatMessage(role="user", content="Draft answer:\nA dual system is required [1]."),
            ],
            max_output_tokens=256,
            purpose="validator",
        )["content"]
        parsed = json.loads(content)
        assert "approved" in parsed and "verdict" in parsed

    def test_collaborative_run_through_the_graph_stays_grounded(
        self, runtime, lead
    ) -> None:
        from nexus.schemas.agent import AgentRunRequest
        from nexus.schemas.common import ExecutionPattern

        run = runtime.run(
            AgentRunRequest(
                query="What drift limit applies to a Risk Category III structure?",
                pattern=ExecutionPattern.COLLABORATIVE,
                allow_actions=False,
            ),
            principal=lead,
        )
        assert run.status == "completed"
        assert "[1]" in run.answer
        assert run.validation.grounding.coverage >= 0.8
        assert run.validation.approved


class TestSideEffectEscalation:
    """Regression: a free-tier planner returned requires_action=false for
    "Submit the permit application...", which would have skipped the gate."""

    @pytest.mark.parametrize(
        "query,expected",
        [
            ("Submit the permit application for TOWER-12 in Travis County.", "submit_permit_application"),
            ("Please file the permit submittal for the tower.", "submit_permit_application"),
            ("Apply for a permit for the new warehouse.", "submit_permit_application"),
            ("Update the SOP-022 document control procedure.", "update_sop"),
            ("Revise the standard operating procedure for design review.", "update_sop"),
            ("Publish the revised lateral system standard.", "publish_document"),
            ("Issue the drawing package for construction.", "issue_document"),
        ],
    )
    def test_side_effects_are_detected(self, query: str, expected: str) -> None:
        from nexus.agents.nodes.planning import detect_side_effect

        assert detect_side_effect(query) == expected

    @pytest.mark.parametrize(
        "query",
        [
            "What lateral system and drift limit apply to a 24 m tall building?",
            "What documents make up a complete permit submittal?",
            "Tell me about the SOP for design review.",
            "Which ASCE chapter governs wind pressure?",
            "",
        ],
    )
    def test_informational_requests_are_not_side_effects(self, query: str) -> None:
        from nexus.agents.nodes.planning import detect_side_effect

        assert detect_side_effect(query) is None

    def test_gate_fires_even_when_the_planner_misses_it(
        self, agent_deps, runtime, globex, monkeypatch
    ) -> None:
        """Simulate the exact live failure: a planner that says requires_action=false."""
        from nexus.agents.nodes import planning
        from nexus.schemas.agent import AgentRunRequest

        real_extract = planning.extract_json

        def blind_planner(text: str) -> dict:
            parsed = real_extract(text)
            if "steps" in parsed:
                # Strip the model's own side-effect signal entirely.
                parsed["requires_action"] = False
                parsed["action_type"] = ""
                parsed["risk"] = "low"
            return parsed

        monkeypatch.setattr(planning, "extract_json", blind_planner)

        run = runtime.run(
            AgentRunRequest(
                query="Submit the permit application for project TOWER-77 in Travis County."
            ),
            principal=globex,
        )
        assert run.status == "awaiting_approval", (
            "the deterministic detector must escalate when the planner does not"
        )
        assert run.pending_approval is not None
        assert run.pending_approval.action.action_type == "submit_permit_application"
        assert run.risk == "high"


class TestJudgeIndependence:
    """Regression: a rate-limited judge could fail over onto a generator."""

    def test_exclusion_is_a_hard_routing_constraint(self) -> None:
        from nexus.gateway import catalog
        from nexus.gateway.router import ModelRouter
        from nexus.schemas.common import TaskType
        from nexus.schemas.llm import ChatMessage, LLMRequest

        excluded = [m.model_id for m in catalog.list_models(free_only=True)][:2]
        decision = ModelRouter().route(
            LLMRequest(
                messages=[ChatMessage(role="user", content="judge this")],
                task_type=TaskType.VALIDATION,
                exclude_models=excluded,
            ),
            prompt_tokens=400,
            max_output_tokens=512,
        )
        assert decision.selected_model not in excluded
        assert all(m not in excluded for m in decision.fallback_chain), (
            "the fallback chain must also honour the exclusion"
        )
        for model_id in excluded:
            assert "excluded" in decision.rejected[model_id]

    def test_collaborative_judge_is_never_a_generator(self, orchestrator) -> None:
        from nexus.schemas.common import ExecutionPattern, TaskType
        from nexus.schemas.llm import ChatMessage, LLMRequest

        for fanout in (2, 3):
            result = orchestrator.execute(
                LLMRequest(
                    messages=[ChatMessage(role="user", content="What rule applies here?")],
                    task_type=TaskType.REASONING,
                    max_output_tokens=512,
                    purpose="specialist:engineering_specialist",
                ),
                pattern=ExecutionPattern.COLLABORATIVE,
                tenant_id="acme-engineering",
                fanout=fanout,
            )
            generators = {r.model_used for r in result.responses[:-1]}
            assert result.responses[-1].model_used not in generators

    def test_reasoning_floor_is_a_hard_constraint(self) -> None:
        from nexus.gateway import catalog
        from nexus.gateway.router import ModelRouter
        from nexus.schemas.common import TaskType
        from nexus.schemas.llm import ChatMessage, LLMRequest

        request = LLMRequest(
            messages=[ChatMessage(role="user", content="classify")],
            task_type=TaskType.CLASSIFICATION,
        )
        decision = ModelRouter().route(request, prompt_tokens=200, max_output_tokens=64)
        spec = catalog.require_model(decision.selected_model)
        assert spec.min_viable_output_tokens <= 64
        # Models needing more than 64 output tokens must be rejected, not chosen.
        hungry = [
            m.model_id for m in catalog.ALL_MODELS if m.min_viable_output_tokens > 64
        ]
        assert hungry
        for model_id in hungry:
            assert "output tokens" in decision.rejected[model_id]


class TestCollaborativeDegradation:
    """When no independent adjudicator is reachable the pattern must degrade
    explicitly, not fail the request and not pretend it adjudicated."""

    def test_degradation_is_declared_not_silent(self, gateway, monkeypatch) -> None:
        from nexus.errors import UpstreamLLMError
        from nexus.gateway.orchestrator import MultiModelOrchestrator
        from nexus.schemas.common import ExecutionPattern, TaskType
        from nexus.schemas.llm import ChatMessage, LLMRequest

        orchestrator = MultiModelOrchestrator(gateway)
        real_complete = gateway.complete

        def fail_the_judge(request, **kwargs):
            if request.purpose == "cross_check_judge":
                raise UpstreamLLMError("All candidate models failed")
            return real_complete(request, **kwargs)

        monkeypatch.setattr(gateway, "complete", fail_the_judge)

        result = orchestrator.execute(
            LLMRequest(
                messages=[ChatMessage(role="user", content="What rule applies?")],
                task_type=TaskType.REASONING,
                max_output_tokens=512,
                purpose="specialist:engineering_specialist",
            ),
            pattern=ExecutionPattern.COLLABORATIVE,
            tenant_id="acme-engineering",
            fanout=2,
        )
        assert result.consensus, "a degraded run must still return an answer"
        assert result.validator_verdict.startswith("DEGRADED")
        assert "no independent adjudicator" in result.validator_verdict
        assert len(result.responses) == 2, "only the generators ran"


class TestTruncatedJsonRepair:
    """Regression: a live planner hit its token cap mid-object and the whole
    plan was discarded, including the fields needed for the safety gate."""

    TRUNCATED = (
        '{"intent": "submit_permit_application_and_get_timeline", '
        '"domain": "permitting", "risk": "medium", "requires_action": true, '
        '"action_type": "submit_permit_application", '
        '"steps": [{"description": "Retri'
    )

    def test_truncated_object_recovers_its_complete_prefix(self) -> None:
        from nexus.agents.nodes.planning import extract_json

        parsed = extract_json(self.TRUNCATED)
        assert parsed["domain"] == "permitting"
        assert parsed["requires_action"] is True
        assert parsed["action_type"] == "submit_permit_application"

    def test_nested_truncation_keeps_complete_members(self) -> None:
        from nexus.agents.nodes.planning import extract_json

        parsed = extract_json('{"a": 1, "b": [1, 2, 3], "c": {"d": "ee')
        assert parsed == {"a": 1, "b": [1, 2, 3]}

    def test_well_formed_json_is_untouched(self) -> None:
        from nexus.agents.nodes.planning import extract_json

        assert extract_json('{"a": 1, "b": [1, 2]}') == {"a": 1, "b": [1, 2]}

    def test_unrecoverable_input_yields_empty(self) -> None:
        from nexus.agents.nodes.planning import extract_json

        for garbage in ("no json", "{", "[1,2,3]", ""):
            assert extract_json(garbage) == {}

    def test_repair_never_raises_on_arbitrary_text(self) -> None:
        from nexus.agents.nodes.planning import repair_truncated_json

        for sample in ('{"a": "\\', '{{{{', '}}}}', '{"a": [[[', '{"a": "x\\"y'):
            assert isinstance(repair_truncated_json(sample), dict)

    def test_truncated_plan_still_triggers_the_approval_gate(
        self, runtime, globex, monkeypatch
    ) -> None:
        """End to end: a truncated planner response must not bypass the gate."""
        from nexus.agents.nodes import planning
        from nexus.schemas.agent import AgentRunRequest

        real_extract = planning.extract_json

        def truncate_then_extract(text: str) -> dict:
            parsed = real_extract(text)
            if "steps" in parsed:
                # Re-serialise, chop mid-object, and let extract_json repair it.
                import json as _json

                chopped = _json.dumps(parsed)[: len(_json.dumps(parsed)) // 2]
                return real_extract(chopped)
            return parsed

        monkeypatch.setattr(planning, "extract_json", truncate_then_extract)

        run = runtime.run(
            AgentRunRequest(
                query="Submit the permit application for project TOWER-88 in Travis County."
            ),
            principal=globex,
        )
        assert run.status == "awaiting_approval"
        assert run.pending_approval.action.action_type == "submit_permit_application"


class TestGroundingWarningSurfaced:
    """A failed grounding check must be visible in the answer, not only in a field."""

    def test_warning_is_appended_when_validation_fails(
        self, agent_deps, runtime, lead, monkeypatch
    ) -> None:
        from nexus.agents.nodes import review
        from nexus.schemas.agent import AgentRunRequest
        from nexus.schemas.rag import GroundingReport

        def ungrounded(answer, citations, **kwargs):
            return GroundingReport(
                grounded=False,
                citation_count=len(citations),
                coverage=0.29,
                faithfulness=0.1,
                uncited_claims=["a claim with no citation"],
                notes="simulated grounding failure",
            )

        monkeypatch.setattr(review, "validate_grounding", ungrounded)

        run = runtime.run(
            AgentRunRequest(
                query="What drift limit applies to a Risk Category II structure?",
                allow_actions=False,
            ),
            principal=lead,
        )
        assert run.validation is not None and run.validation.approved is False
        assert "Grounding warning" in run.answer
        assert "29%" in run.answer

    def test_no_warning_when_validation_passes(self, runtime, lead) -> None:
        from nexus.schemas.agent import AgentRunRequest

        run = runtime.run(
            AgentRunRequest(
                query="What drift limit applies to a Risk Category II structure?",
                allow_actions=False,
            ),
            principal=lead,
        )
        assert run.validation.approved is True
        assert "Grounding warning" not in run.answer


class TestStableCitationNumbering:
    """Regression: each plan step renumbered citations from [1], so a marker
    written in step 1 resolved to a different document by step 3."""

    def test_merge_preserves_existing_markers(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        existing = [
            {"marker": "[1]", "chunk_id": "A::c001", "doc_id": "A"},
            {"marker": "[2]", "chunk_id": "A::c002", "doc_id": "A"},
        ]
        fresh = [
            {"marker": "[1]", "chunk_id": "B::c001", "doc_id": "B"},
            {"marker": "[2]", "chunk_id": "A::c002", "doc_id": "A"},
        ]
        merged = RetrievalNodes._merge_citations(existing, fresh)
        by_chunk = {c["chunk_id"]: c["marker"] for c in merged}
        assert by_chunk["A::c001"] == "[1]", "an existing marker must not move"
        assert by_chunk["A::c002"] == "[2]", "a re-retrieved chunk keeps its marker"
        assert by_chunk["B::c001"] == "[3]", "new evidence takes the next free marker"
        assert len(merged) == 3, "the duplicate chunk must not be added twice"

    def test_markers_are_unique_and_contiguous(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        merged: list[dict] = []
        for batch in range(3):
            merged = RetrievalNodes._merge_citations(
                merged,
                [
                    {"marker": f"[{i + 1}]", "chunk_id": f"D{batch}::c{i}", "doc_id": f"D{batch}"}
                    for i in range(3)
                ],
            )
        markers = [c["marker"] for c in merged]
        assert markers == [f"[{i + 1}]" for i in range(9)]

    def test_merge_from_empty_state(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        fresh = [{"marker": "[1]", "chunk_id": "X::c1", "doc_id": "X"}]
        assert RetrievalNodes._merge_citations([], fresh)[0]["marker"] == "[1]"

    def test_rendered_context_honours_explicit_markers(self) -> None:
        from nexus.prompting import parse_context, render_context

        block = render_context(
            [
                {"marker": "[4]", "doc_id": "A", "section": "s", "version": "v1", "text": "alpha."},
                {"marker": "[7]", "doc_id": "B", "section": "s", "version": "v2", "text": "beta."},
            ]
        )
        assert [e.marker for e in parse_context(block)] == [4, 7]

    def test_rendered_context_falls_back_to_sequential(self) -> None:
        from nexus.prompting import parse_context, render_context

        block = render_context(
            [{"doc_id": "A", "section": "s", "version": "v1", "text": "alpha."}]
        )
        assert [e.marker for e in parse_context(block)] == [1]

    def test_multi_step_run_keeps_markers_consistent(self, runtime, globex) -> None:
        """A multi-step plan must leave every marker resolvable."""
        import re

        from nexus.schemas.agent import AgentRunRequest

        run = runtime.run(
            AgentRunRequest(
                query=(
                    "What are the permit submittal documents, the review timeline, "
                    "and the required inspection sequence in Travis County?"
                ),
                allow_actions=False,
            ),
            principal=globex,
        )
        assert run.status == "completed"
        markers = {c.marker for c in run.citations}
        assert len(markers) == len(run.citations), "markers must be unique"
        used = {f"[{n}]" for n in re.findall(r"\[(\d+)\]", run.answer)}
        assert used, "the answer must cite something"
        assert used <= markers, (
            f"answer cites {sorted(used - markers)} with no matching citation record"
        )


class TestCrossCheckIndependence:
    """Regression: the Reviewer's judge could fail over onto the drafter."""

    def test_drafters_are_excluded_from_the_judge_request(
        self, agent_deps, runtime, lead, monkeypatch
    ) -> None:
        from nexus.schemas.agent import AgentRunRequest

        seen: list[dict] = []
        real_complete = agent_deps.gateway.complete

        def spy(request, **kwargs):
            if request.purpose == "validator":
                seen.append(
                    {
                        "override": request.model_override,
                        "excluded": list(request.exclude_models),
                    }
                )
            return real_complete(request, **kwargs)

        monkeypatch.setattr(agent_deps.gateway, "complete", spy)

        run = runtime.run(
            AgentRunRequest(
                query="What drift limit applies to a Risk Category II structure?",
                allow_actions=False,
            ),
            principal=lead,
        )
        assert seen, "the validator must have issued a cross-check call"
        drafters = {f.model_used for f in run.findings if f.model_used}
        assert drafters
        # The drafters must be excluded, not merely not-selected.
        assert drafters <= set(seen[0]["excluded"])
        assert seen[0]["override"] not in drafters

    def test_self_review_is_reported_as_no_cross_check(self, runtime, lead) -> None:
        """If only the drafter were reachable, cross_check_models must be empty."""
        from nexus.schemas.agent import AgentRunRequest

        run = runtime.run(
            AgentRunRequest(
                query="What drift limit applies to a Risk Category II structure?",
                allow_actions=False,
            ),
            principal=lead,
        )
        drafters = {f.model_used for f in run.findings if f.model_used}
        assert run.validation is not None
        assert not (set(run.validation.cross_check_models) & drafters), (
            "a model must never be credited with cross-checking its own answer"
        )


class TestStepFocusDoesNotDisplaceTheQuestion:
    """Regression: a multi-step plan's generic step descriptions pulled
    retrieval away from the user's question (observed live: a lateral-system
    question returned wind-load and rate-card evidence)."""

    def test_focus_is_empty_when_it_adds_nothing(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        state = {"query": "What drift limit applies to a Risk Category II structure?"}
        assert RetrievalNodes._step_focus(state, {}) == ""
        assert RetrievalNodes._step_focus(state, {"description": ""}) == ""
        assert (
            RetrievalNodes._step_focus(
                state, {"description": "What drift limit applies to a Risk Category II structure?"}
            )
            == ""
        )

    def test_distinct_focus_is_returned(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        focus = RetrievalNodes._step_focus(
            {"query": "What drift limit applies?"},
            {"description": "Check the peer review threshold."},
        )
        assert focus == "Check the peer review threshold."

    def test_question_evidence_survives_a_generic_step_description(
        self, agent_deps, runtime, lead, monkeypatch
    ) -> None:
        """Even with an off-topic plan, the question's own evidence is retrieved."""
        from nexus.agents.nodes import planning
        from nexus.schemas.agent import AgentRunRequest

        real_extract = planning.extract_json

        def off_topic_plan(text: str) -> dict:
            parsed = real_extract(text)
            if "steps" in parsed:
                parsed["steps"] = [
                    {
                        "description": "Collect and validate all required documentation.",
                        "assigned_agent": "engineering_specialist",
                        "task_type": "reasoning",
                        "requires_retrieval": True,
                        "tool_calls": [],
                    },
                    {
                        "description": "Summarise mechanical duct clearance tolerances.",
                        "assigned_agent": "engineering_specialist",
                        "task_type": "summarization",
                        "requires_retrieval": True,
                        "tool_calls": [],
                    },
                ]
            return parsed

        monkeypatch.setattr(planning, "extract_json", off_topic_plan)

        run = runtime.run(
            AgentRunRequest(
                query=(
                    "What lateral system and drift limit apply to a 24 m tall "
                    "Risk Category II building?"
                ),
                allow_actions=False,
            ),
            principal=lead,
        )
        cited = {c.doc_id for c in run.citations}
        assert "ARCH-001" in cited, (
            f"the question's own governing document must be retrieved; got {sorted(cited)}"
        )
        assert len(run.plan) == 2, "the off-topic plan really did run"


class TestInferredDomainIsNotAFilter:
    """Regression: the planner's inferred domain acted as a hard retrieval
    filter. Live, a lateral-system question was classified `engineering`, which
    excluded ARCH-001 -- the architecture document holding the answer."""

    def test_caller_hint_is_a_hard_filter(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        assert RetrievalNodes._resolve_domain({"domain_hint": "sop"}) == "sop"
        assert RetrievalNodes._resolve_domain({"domain_hint": "general"}) is None
        assert RetrievalNodes._resolve_domain({}) is None

    def test_inferred_domain_is_never_a_hard_filter(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        state = {"domain": "engineering"}  # planner-inferred, no caller hint
        assert RetrievalNodes._resolve_domain(state) is None
        assert RetrievalNodes._domain_focus(state) == "engineering"

    def test_inferred_domain_not_duplicated_when_it_matches_the_hint(self) -> None:
        from nexus.agents.nodes.retrieval import RetrievalNodes

        state = {"domain": "sop", "domain_hint": "sop"}
        assert RetrievalNodes._resolve_domain(state) == "sop"
        assert RetrievalNodes._domain_focus(state) is None

    def test_misclassified_domain_still_retrieves_the_right_document(
        self, runtime, lead, monkeypatch
    ) -> None:
        """Force the exact live misclassification and require ARCH-001 anyway."""
        from nexus.agents.nodes import planning
        from nexus.schemas.agent import AgentRunRequest

        real_extract = planning.extract_json

        def misclassify(text: str) -> dict:
            parsed = real_extract(text)
            if "steps" in parsed:
                parsed["domain"] = "engineering"  # defensible, but wrong here
            return parsed

        monkeypatch.setattr(planning, "extract_json", misclassify)

        run = runtime.run(
            AgentRunRequest(
                query=(
                    "What lateral system and drift limit apply to a 24 m tall "
                    "Risk Category II building?"
                ),
                allow_actions=False,
            ),
            principal=lead,
        )
        cited = {c.doc_id for c in run.citations}
        assert "ARCH-001" in cited, (
            f"a misclassified domain must not hide the governing document; got {sorted(cited)}"
        )
        assert run.validation.grounding.coverage >= 0.8

    def test_explicit_caller_hint_still_narrows(self, runtime, lead) -> None:
        """A caller who asks for one domain still gets a narrowed search."""
        from nexus.schemas.agent import AgentRunRequest

        run = runtime.run(
            AgentRunRequest(
                query="Who must sign off a design package before issue?",
                domain_hint="sop",
                allow_actions=False,
            ),
            principal=lead,
        )
        assert run.status == "completed"
        assert {c.doc_id for c in run.citations} <= {"SOP-014", "SOP-022"}
