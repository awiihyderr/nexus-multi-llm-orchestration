"""LangGraph agent runtime: planning, graph flow, state, HITL and persistence."""

from __future__ import annotations

import pytest

from nexus.agents.nodes.deps import principal_from_state
from nexus.agents.nodes.planning import extract_json
from nexus.agents.state import initial_state, merge_usage, usage_from_response
from nexus.errors import ApprovalNotFoundError, InvalidApprovalStateError
from nexus.persistence.repositories import ApprovalRepository, EventRepository, RunRepository
from nexus.schemas.agent import AgentRunRequest
from nexus.schemas.approvals import ApprovalDecisionRequest, ApprovalStatus
from nexus.schemas.common import ExecutionPattern

READ_ONLY_QUERY = (
    "What lateral system and drift limit apply to a 24 m tall Risk Category II building?"
)
PERMIT_ACTION_QUERY = (
    "Submit the permit application for project TOWER-12 in Travis County "
    "and give me the review timeline."
)
SOP_ACTION_QUERY = (
    "Update the SOP-022 document control procedure to require citing version strings."
)


# --- State ------------------------------------------------------------------


class TestAgentState:
    def test_usage_reducer_is_additive(self) -> None:
        merged = merge_usage(
            {"prompt_tokens": 10, "total_tokens": 15, "estimated_cost_usd": 0.001, "llm_calls": 1},
            {"prompt_tokens": 5, "total_tokens": 8, "estimated_cost_usd": 0.002, "llm_calls": 1},
        )
        assert merged["prompt_tokens"] == 15
        assert merged["total_tokens"] == 23
        assert merged["estimated_cost_usd"] == pytest.approx(0.003)
        assert merged["llm_calls"] == 2

    def test_usage_reducer_tolerates_missing_sides(self) -> None:
        assert merge_usage(None, None)["total_tokens"] == 0
        assert merge_usage({"total_tokens": 4}, None)["total_tokens"] == 4

    def test_initial_state_is_fully_populated(self, lead) -> None:
        state = initial_state(
            run_id="r", thread_id="t", tenant_id=lead.tenant_id,
            principal_id=lead.principal_id, principal_role=lead.role,
            principal_groups=list(lead.groups), principal_scopes=list(lead.scopes),
            query="q", pattern="independent", latency_class="standard",
            require_free=False, max_output_tokens=256, domain_hint=None,
            allow_actions=True, trace_id="trc", request_id="req",
        )
        assert state["status"] == "running"
        assert state["findings"] == []
        assert state["usage"]["total_tokens"] == 0

    def test_principal_round_trips_through_state(self, lead) -> None:
        """A resumed run must execute under the identity it started with."""
        state = initial_state(
            run_id="r", thread_id="t", tenant_id=lead.tenant_id,
            principal_id=lead.principal_id, principal_role=lead.role,
            principal_groups=list(lead.groups), principal_scopes=list(lead.scopes),
            query="q", pattern="independent", latency_class="standard",
            require_free=False, max_output_tokens=None, domain_hint=None,
            allow_actions=True, trace_id="trc", request_id="req",
        )
        rebuilt = principal_from_state(state)
        assert rebuilt.tenant_id == lead.tenant_id
        assert rebuilt.role == lead.role
        assert set(rebuilt.groups) == set(lead.groups)
        assert set(rebuilt.scopes) == set(lead.scopes)

    def test_usage_projection_from_a_response(self, gateway) -> None:
        from nexus.schemas.llm import ChatMessage, LLMRequest

        response = gateway.complete(
            LLMRequest(messages=[ChatMessage(role="user", content="hello")]),
            tenant_id="acme-engineering",
        )
        projected = usage_from_response(response)
        assert projected["total_tokens"] == response.usage.total_tokens
        assert projected["llm_calls"] == 1


class TestJsonExtraction:
    def test_plain_json_parses(self) -> None:
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_json_parses(self) -> None:
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_json_wrapped_in_prose_parses(self) -> None:
        assert extract_json('Sure! {"a": 1} Hope that helps.') == {"a": 1}

    def test_unparseable_input_degrades_to_empty(self) -> None:
        assert extract_json("no json here at all") == {}
        assert extract_json("{not valid json") == {}

    def test_non_object_json_degrades_to_empty(self) -> None:
        assert extract_json("[1, 2, 3]") == {}


# --- Graph topology ---------------------------------------------------------


class TestGraphTopology:
    def test_all_expected_nodes_are_present(self, runtime) -> None:
        described = runtime.workflow.describe()
        assert described["nodes"] == [
            "intake", "planner", "supervisor", "retrieve", "tools", "specialist",
            "validator", "propose_action", "approval_gate", "execute_action", "finalize",
        ]
        assert described["interrupt_node"] == "approval_gate"
        assert described["checkpointer"]["backend"] == "sqlite"

    def test_checkpointer_file_is_created(self, runtime) -> None:
        assert runtime.workflow.checkpoint_path.exists()


# --- Read-only runs ---------------------------------------------------------


class TestReadOnlyRun:
    @pytest.fixture
    def run(self, runtime, lead):
        return runtime.run(AgentRunRequest(query=READ_ONLY_QUERY), principal=lead)

    def test_completes_without_approval(self, run) -> None:
        assert run.status == "completed"
        assert run.pending_approval is None
        assert run.executed_action is None

    def test_produces_a_grounded_cited_answer(self, run) -> None:
        assert run.answer
        assert run.citations
        assert "[1]" in run.answer
        for citation in run.citations:
            assert citation.doc_id
            assert citation.version
            assert citation.section

    def test_citations_come_only_from_the_callers_tenant(self, run) -> None:
        assert all(c.doc_id.startswith(("ARCH", "ENG", "SOP-0")) for c in run.citations)

    def test_validation_passes_with_full_coverage(self, run) -> None:
        assert run.validation is not None
        assert run.validation.approved
        assert run.validation.grounding.coverage >= 0.8
        assert run.validation.grounding.faithfulness > 0.5

    def test_cross_check_uses_a_different_provider(self, run) -> None:
        from nexus.gateway import catalog

        assert run.validation.cross_check_models
        judge = catalog.require_model(run.validation.cross_check_models[0])
        drafters = {
            catalog.require_model(f.model_used).provider
            for f in run.findings
            if catalog.get_model(f.model_used)
        }
        assert judge.provider not in drafters

    def test_plan_assigns_a_specialist(self, run) -> None:
        assert run.plan
        assert all(step.assigned_agent.endswith("_specialist") for step in run.plan)

    def test_node_timeline_is_recorded_in_order(self, run) -> None:
        nodes = [s.node for s in run.steps]
        assert nodes[0] == "intake"
        assert nodes[1] == "planner"
        assert nodes[-1] == "finalize"
        assert "retrieve" in nodes and "specialist" in nodes and "validator" in nodes
        assert all(s.duration_ms >= 0 for s in run.steps)

    def test_run_is_free_in_mock_mode(self, run) -> None:
        assert run.usage.estimated_cost_usd == 0.0
        assert run.usage.total_tokens > 0

    def test_routing_decisions_are_captured_per_call(self, run) -> None:
        assert len(run.routing_decisions) >= 2  # planner + specialist (+ validator)
        assert all(d.selected_model and d.rationale for d in run.routing_decisions)

    def test_correlation_ids_are_returned(self, run) -> None:
        assert run.trace_id.startswith("trc_")
        assert run.request_id.startswith("req_")

    def test_run_is_persisted(self, run, runtime) -> None:
        stored = RunRepository(runtime.deps.db).get(run.run_id, run.tenant_id)
        assert stored is not None
        assert stored["status"] == "completed"
        assert stored["response"]["answer"] == run.answer

    def test_completion_event_is_emitted(self, run, runtime) -> None:
        events = EventRepository(runtime.deps.db).list_for_tenant(run.tenant_id)
        assert any(e["event_type"] == "run.completed" for e in events)


class TestRefusalWhenNoEvidence:
    def test_agent_refuses_rather_than_inventing(self, runtime, contractor) -> None:
        """A contractor asking about the restricted rate card has no evidence."""
        run = runtime.run(
            AgentRunRequest(
                query="What is the exact billable hourly rate for a principal engineer?",
                allow_actions=False,
            ),
            principal=contractor,
        )
        assert run.status == "completed"
        assert all(c.doc_id != "ENG-030" for c in run.citations)
        assert "285" not in run.answer, "the restricted figure must never appear"


# --- Execution patterns through the graph -----------------------------------


class TestPatternsThroughGraph:
    @pytest.mark.parametrize(
        "pattern",
        [
            ExecutionPattern.INDEPENDENT,
            ExecutionPattern.PARALLEL,
            ExecutionPattern.SEQUENTIAL,
            ExecutionPattern.COLLABORATIVE,
        ],
    )
    def test_every_pattern_produces_a_grounded_answer(
        self, runtime, lead, pattern: ExecutionPattern
    ) -> None:
        run = runtime.run(
            AgentRunRequest(query=READ_ONLY_QUERY, pattern=pattern, allow_actions=False),
            principal=lead,
        )
        assert run.status == "completed"
        assert run.answer and run.citations
        assert run.usage.estimated_cost_usd == 0.0

    def test_collaborative_consults_more_models_than_independent(self, runtime, lead) -> None:
        independent = runtime.run(
            AgentRunRequest(
                query=READ_ONLY_QUERY,
                pattern=ExecutionPattern.INDEPENDENT,
                allow_actions=False,
            ),
            principal=lead,
        )
        collaborative = runtime.run(
            AgentRunRequest(
                query=READ_ONLY_QUERY,
                pattern=ExecutionPattern.COLLABORATIVE,
                allow_actions=False,
            ),
            principal=lead,
        )
        assert len(collaborative.routing_decisions) > len(independent.routing_decisions)

    def test_free_only_runs_use_only_free_models(self, runtime, lead) -> None:
        from nexus.gateway import catalog

        run = runtime.run(
            AgentRunRequest(
                query=READ_ONLY_QUERY,
                pattern=ExecutionPattern.PARALLEL,
                require_free_models=True,
                allow_actions=False,
            ),
            principal=lead,
        )
        assert all(
            catalog.require_model(d.selected_model).is_free for d in run.routing_decisions
        )
        assert run.usage.shadow_cost_usd == 0.0


# --- Tool use through the graph ---------------------------------------------


class TestToolUseThroughGraph:
    def test_permitting_query_invokes_the_code_lookup_tool(self, runtime, globex) -> None:
        run = runtime.run(
            AgentRunRequest(
                query="What are the permit submittal documents and review timeline "
                "for Travis County?",
                allow_actions=False,
            ),
            principal=globex,
        )
        tools = {t.tool_name for t in run.tool_invocations}
        assert "lookup_building_code" in tools
        assert all(t.ok for t in run.tool_invocations)

    def test_mutating_tool_is_never_auto_invoked(self, runtime, globex) -> None:
        run = runtime.run(AgentRunRequest(query=PERMIT_ACTION_QUERY), principal=globex)
        assert all(
            t.tool_name != "submit_permit_application" for t in run.tool_invocations
        ), "a mutating tool must only run behind the approval gate"


# --- Human-in-the-loop ------------------------------------------------------


class TestHumanInTheLoop:
    @pytest.fixture
    def paused(self, runtime, globex):
        return runtime.run(AgentRunRequest(query=PERMIT_ACTION_QUERY), principal=globex)

    def test_high_risk_action_pauses_the_run(self, paused) -> None:
        assert paused.status == "awaiting_approval"
        assert paused.pending_approval is not None
        assert paused.executed_action is None
        assert paused.risk == "high"

    def test_proposal_describes_the_action_precisely(self, paused) -> None:
        action = paused.pending_approval.action
        assert action.action_type == "submit_permit_application"
        assert action.reversible is False
        assert "TOWER-12" in action.summary
        assert action.payload["jurisdiction"] == "travis-county-tx"
        assert action.justification

    def test_approval_is_persisted_as_pending(self, paused, runtime) -> None:
        record = ApprovalRepository(runtime.deps.db).get(
            paused.pending_approval.approval_id, paused.tenant_id
        )
        assert record.status is ApprovalStatus.PENDING
        assert record.thread_id == paused.thread_id

    def test_request_event_is_emitted(self, paused, runtime) -> None:
        events = EventRepository(runtime.deps.db).list_for_tenant(paused.tenant_id)
        assert any(e["event_type"] == "approval.requested" for e in events)

    def test_thread_reports_itself_as_interrupted(self, paused, runtime, globex) -> None:
        state = runtime.thread_state(paused.thread_id, globex)
        assert state["interrupted"]
        assert "approval_gate" in state["next_nodes"]

    def test_approving_executes_the_action(self, paused, runtime, globex) -> None:
        resumed = runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(decision="approve", reason="Verified."),
            principal=globex,
        )
        assert resumed.status == "completed"
        assert resumed.executed_action["ok"] is True
        assert resumed.executed_action["executor"] == "mcp-tool:submit_permit_application"
        assert resumed.executed_action["result"]["confirmation_number"].startswith("PMT-")
        assert not runtime.pending_approvals(globex)

    def test_rejecting_executes_nothing(self, runtime, globex) -> None:
        paused = runtime.run(
            AgentRunRequest(query=PERMIT_ACTION_QUERY), principal=globex
        )
        resumed = runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(decision="reject", reason="Valuation unverified."),
            principal=globex,
        )
        assert resumed.status == "rejected"
        assert resumed.executed_action is None
        assert "rejected" in resumed.answer.lower()
        assert "Valuation unverified" in resumed.answer

    def test_editing_substitutes_the_human_payload(self, runtime, globex) -> None:
        paused = runtime.run(
            AgentRunRequest(query=PERMIT_ACTION_QUERY), principal=globex
        )
        resumed = runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(
                decision="edit",
                reason="Corrected valuation after QS review.",
                edited_payload={
                    "project_ref": "TOWER-12",
                    "jurisdiction": "travis-county-tx",
                    "declared_valuation_usd": 9_750_000,
                    "documents": [
                        "signed_application",
                        "construction_documents",
                        "structural_calculations",
                        "site_plan",
                    ],
                },
            ),
            principal=globex,
        )
        assert resumed.status == "completed"
        result = resumed.executed_action["result"]
        assert result["declared_valuation_usd"] == 9_750_000
        assert result["permit_fee_usd"] == pytest.approx(9_750_000 * 0.0085)
        assert resumed.executed_action["payload_edited"] is True

    def test_edited_payload_is_revalidated(self, runtime, globex) -> None:
        """A human-typed payload gets the same schema scrutiny as a model's."""
        paused = runtime.run(
            AgentRunRequest(query=PERMIT_ACTION_QUERY), principal=globex
        )
        resumed = runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(
                decision="edit",
                reason="Typo in the valuation.",
                edited_payload={
                    "project_ref": "TOWER-12",
                    "jurisdiction": "mars-colony-1",  # not a valid enum value
                    "declared_valuation_usd": 1000,
                },
            ),
            principal=globex,
        )
        assert resumed.status == "completed"
        assert resumed.executed_action["ok"] is False
        assert "jurisdiction" in resumed.executed_action["error"]

    def test_edit_without_a_payload_is_rejected(self, paused, runtime, globex) -> None:
        with pytest.raises(InvalidApprovalStateError):
            runtime.resume(
                approval_id=paused.pending_approval.approval_id,
                decision=ApprovalDecisionRequest(decision="edit"),
                principal=globex,
            )

    def test_deciding_twice_is_refused(self, paused, runtime, globex) -> None:
        approval_id = paused.pending_approval.approval_id
        runtime.resume(
            approval_id=approval_id,
            decision=ApprovalDecisionRequest(decision="approve"),
            principal=globex,
        )
        with pytest.raises(InvalidApprovalStateError):
            runtime.resume(
                approval_id=approval_id,
                decision=ApprovalDecisionRequest(decision="approve"),
                principal=globex,
            )

    def test_another_tenant_cannot_decide(self, paused, runtime, lead) -> None:
        with pytest.raises(ApprovalNotFoundError):
            runtime.resume(
                approval_id=paused.pending_approval.approval_id,
                decision=ApprovalDecisionRequest(decision="approve"),
                principal=lead,
            )

    def test_resuming_does_not_duplicate_the_approval(self, paused, runtime, globex) -> None:
        """Regression: pre-interrupt work must not re-run on resume."""
        runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(decision="approve"),
            principal=globex,
        )
        history = ApprovalRepository(runtime.deps.db).list_for_thread(
            paused.thread_id, globex.tenant_id
        )
        assert len(history) == 1

    def test_disallowing_actions_suppresses_the_gate(self, runtime, globex) -> None:
        run = runtime.run(
            AgentRunRequest(query=PERMIT_ACTION_QUERY, allow_actions=False),
            principal=globex,
        )
        assert run.status == "completed"
        assert run.pending_approval is None

    def test_document_write_action_creates_a_new_version(self, runtime, lead) -> None:
        paused = runtime.run(AgentRunRequest(query=SOP_ACTION_QUERY), principal=lead)
        assert paused.status == "awaiting_approval"
        assert paused.pending_approval.action.action_type == "update_sop"
        assert paused.pending_approval.action.reversible is True

        resumed = runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(decision="approve", reason="Reviewed."),
            principal=lead,
        )
        assert resumed.status == "completed"
        executed = resumed.executed_action
        assert executed["ok"] is True
        assert executed["executor"] == "connector:write_document"
        receipt = executed["result"]
        assert receipt["doc_id"] == "SOP-022"
        assert receipt["new_version"] != receipt["previous_version"]
        assert receipt["written_by"] == lead.principal_id

    def test_executed_event_is_emitted(self, paused, runtime, globex) -> None:
        runtime.resume(
            approval_id=paused.pending_approval.approval_id,
            decision=ApprovalDecisionRequest(decision="approve"),
            principal=globex,
        )
        events = EventRepository(runtime.deps.db).list_for_tenant(globex.tenant_id)
        assert any(e["event_type"] == "action.executed" for e in events)


# --- Thread continuity ------------------------------------------------------


class TestThreadPersistence:
    def test_a_thread_can_be_continued(self, runtime, lead) -> None:
        first = runtime.run(
            AgentRunRequest(query=READ_ONLY_QUERY, allow_actions=False), principal=lead
        )
        second = runtime.run(
            AgentRunRequest(
                query="And what applies above 75 m?",
                thread_id=first.thread_id,
                allow_actions=False,
            ),
            principal=lead,
        )
        assert second.thread_id == first.thread_id
        assert second.run_id != first.run_id
        assert second.status == "completed"

    def test_thread_state_is_tenant_scoped(self, runtime, lead, globex) -> None:
        run = runtime.run(
            AgentRunRequest(query=READ_ONLY_QUERY, allow_actions=False), principal=lead
        )
        assert runtime.thread_state(run.thread_id, lead)["status"] == "completed"
        with pytest.raises(ApprovalNotFoundError):
            runtime.thread_state(run.thread_id, globex)

    def test_unknown_thread_reports_empty_state(self, runtime, lead) -> None:
        state = runtime.thread_state("thr_does_not_exist", lead)
        assert state["interrupted"] is False
        assert state["status"] is None
