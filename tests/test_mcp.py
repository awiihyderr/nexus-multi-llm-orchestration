"""MCP tool plane: schema validation, authorisation, handlers and both transports."""

from __future__ import annotations

import pytest

from nexus.errors import (
    PermissionDeniedError,
    ToolNotFoundError,
    ToolValidationError,
)
from nexus.mcp_layer.registry import ToolContext, build_registry
from nexus.mcp_layer.tools.estimator import SCOPE_ITEMS
from nexus.mcp_layer.tools.permitting import JURISDICTIONS, TOPICS

SUBMITTAL = [
    "signed_application",
    "construction_documents",
    "structural_calculations",
    "site_plan",
]


# --- Registry ---------------------------------------------------------------


class TestToolRegistry:
    def test_expected_tools_are_registered(self, tool_client) -> None:
        assert set(tool_client.tool_names()) == {
            "estimate_cost_schedule",
            "list_available_documents",
            "lookup_building_code",
            "search_project_knowledge",
            "submit_permit_application",
        }

    def test_every_tool_declares_a_valid_schema_and_risk(self, tool_client) -> None:
        for definition in tool_client.registry.definitions():
            descriptor = definition.mcp_descriptor()
            assert descriptor["inputSchema"]["type"] == "object"
            assert descriptor["annotations"]["riskTier"] in {
                "low", "medium", "high", "critical"
            }
            assert descriptor["annotations"]["requiredScopes"]
            assert descriptor["description"]

    def test_only_the_permit_submission_mutates(self, tool_client) -> None:
        mutating = [
            d.name for d in tool_client.registry.definitions() if not d.read_only
        ]
        assert mutating == ["submit_permit_application"]

    def test_mutating_tool_requires_human_approval(self, tool_client) -> None:
        assert tool_client.requires_approval("submit_permit_application")
        assert not tool_client.requires_approval("lookup_building_code")

    def test_unknown_tool_raises(self, tool_client, lead) -> None:
        with pytest.raises(ToolNotFoundError):
            tool_client.call("no_such_tool", {}, principal=lead)

    def test_malformed_schema_is_rejected_at_registration(self) -> None:
        from nexus.mcp_layer.registry import ToolDefinition, ToolRegistry

        registry = ToolRegistry()
        with pytest.raises(ToolValidationError):
            registry.register(
                ToolDefinition(
                    name="broken",
                    title="broken",
                    description="broken",
                    input_schema={"type": "not-a-real-type"},
                    handler=lambda a, c: {},
                )
            )


# --- Authorisation ----------------------------------------------------------


class TestToolAuthorisation:
    def test_tool_listing_is_filtered_by_scope(self, tool_client, lead, contractor) -> None:
        lead_tools = {t["name"] for t in tool_client.list_tools(lead)}
        contractor_tools = {t["name"] for t in tool_client.list_tools(contractor)}
        assert "estimate_cost_schedule" in lead_tools
        # The contractor holds rag:search but not tools:invoke.
        assert contractor_tools == {"list_available_documents", "search_project_knowledge"}

    def test_missing_scope_is_denied(self, tool_client, contractor) -> None:
        with pytest.raises(PermissionDeniedError) as exc:
            tool_client.call(
                "estimate_cost_schedule",
                {"scope_items": [{"item": "site_works", "quantity": 10}]},
                principal=contractor,
            )
        assert "tools:invoke" in exc.value.details["missing_scopes"]

    def test_admin_wildcard_scope_permits_everything(self, tool_client, tenancy) -> None:
        admin = tenancy.authenticate("nexus-demo-admin")
        assert len(tool_client.list_tools(admin)) == len(tool_client.tool_names())


# --- Schema validation ------------------------------------------------------


class TestSchemaValidation:
    def test_enum_violation_is_rejected_before_the_handler_runs(
        self, tool_client, globex
    ) -> None:
        with pytest.raises(ToolValidationError) as exc:
            tool_client.call(
                "lookup_building_code",
                {"jurisdiction": "mars-colony-1", "topic": "setbacks"},
                principal=globex,
            )
        assert "jurisdiction" in str(exc.value.details["violations"][0])

    def test_missing_required_property_is_rejected(self, tool_client, globex) -> None:
        with pytest.raises(ToolValidationError):
            tool_client.call("lookup_building_code", {"topic": "setbacks"}, principal=globex)

    def test_unexpected_property_is_rejected(self, tool_client, globex) -> None:
        with pytest.raises(ToolValidationError):
            tool_client.call(
                "lookup_building_code",
                {"jurisdiction": JURISDICTIONS[0], "topic": TOPICS[0], "sneaky": 1},
                principal=globex,
            )

    def test_numeric_bound_is_enforced(self, tool_client, globex) -> None:
        with pytest.raises(ToolValidationError):
            tool_client.call(
                "submit_permit_application",
                {
                    "project_ref": "P-1",
                    "jurisdiction": JURISDICTIONS[0],
                    "declared_valuation_usd": -5,
                },
                principal=globex,
            )


# --- Handlers ---------------------------------------------------------------


class TestPermittingTools:
    def test_code_lookup_returns_a_citable_requirement(self, tool_client, globex) -> None:
        result = tool_client.call(
            "lookup_building_code",
            {"jurisdiction": "travis-county-tx", "topic": "review_timeline"},
            principal=globex,
        )
        assert result.ok
        assert "15 business days" in result.result["requirement"]
        citation = result.result["citation"]
        assert citation["doc_id"] == "PERM-101"
        assert citation["version"] == "v4.2"
        assert citation["section"]

    def test_unknown_topic_for_a_jurisdiction_fails_cleanly(self, tool_client, globex) -> None:
        result = tool_client.call(
            "lookup_building_code",
            {"jurisdiction": "city-of-austin-tx", "topic": "inspections"},
            principal=globex,
        )
        assert not result.ok
        assert "inspections" in result.error

    def test_incomplete_submittal_is_refused(self, tool_client, globex) -> None:
        result = tool_client.call(
            "submit_permit_application",
            {
                "project_ref": "TOWER-12",
                "jurisdiction": "travis-county-tx",
                "declared_valuation_usd": 4_200_000,
                "documents": ["signed_application"],
            },
            principal=globex,
        )
        assert not result.ok
        assert "incomplete" in result.error.lower()

    def test_complete_submittal_computes_fees_from_the_code(self, tool_client, globex) -> None:
        result = tool_client.call(
            "submit_permit_application",
            {
                "project_ref": "TOWER-12",
                "jurisdiction": "travis-county-tx",
                "declared_valuation_usd": 4_200_000,
                "documents": SUBMITTAL,
            },
            principal=globex,
        )
        assert result.ok
        payload = result.result
        # PERM-101 Section 4: 0.0085 of valuation, review at 65% of the permit fee.
        assert payload["permit_fee_usd"] == pytest.approx(4_200_000 * 0.0085)
        assert payload["plan_review_fee_usd"] == pytest.approx(payload["permit_fee_usd"] * 0.65)
        assert payload["status"] == "submitted"

    def test_minimum_fee_applies_to_small_valuations(self, tool_client, globex) -> None:
        result = tool_client.call(
            "submit_permit_application",
            {
                "project_ref": "SHED-1",
                "jurisdiction": "travis-county-tx",
                "declared_valuation_usd": 1000,
                "documents": SUBMITTAL,
            },
            principal=globex,
        )
        assert result.result["permit_fee_usd"] == 650.0

    def test_confirmation_numbers_are_deterministic(self, tool_client, globex) -> None:
        args = {
            "project_ref": "TOWER-12",
            "jurisdiction": "travis-county-tx",
            "declared_valuation_usd": 4_200_000,
            "documents": SUBMITTAL,
        }
        first = tool_client.call("submit_permit_application", args, principal=globex)
        second = tool_client.call("submit_permit_application", args, principal=globex)
        assert first.result["confirmation_number"] == second.result["confirmation_number"]


class TestEstimatorTool:
    def test_estimate_is_deterministic_and_itemised(self, tool_client, lead) -> None:
        args = {
            "scope_items": [
                {"item": "structural_steel_frame", "quantity": 420},
                {"item": "curtain_wall_facade", "quantity": 6800},
            ],
            "design_stage": "schematic",
            "parallel_crews": 3,
        }
        first = tool_client.call("estimate_cost_schedule", args, principal=lead)
        second = tool_client.call("estimate_cost_schedule", args, principal=lead)
        assert first.result == second.result
        assert len(first.result["line_items"]) == 2
        assert first.result["total_cost_usd"] > first.result["direct_cost_usd"]
        assert first.result["assumptions"]

    def test_contingency_follows_design_maturity(self, tool_client, lead) -> None:
        def total(stage: str) -> float:
            return tool_client.call(
                "estimate_cost_schedule",
                {"scope_items": [{"item": "site_works", "quantity": 500}], "design_stage": stage},
                principal=lead,
            ).result["total_cost_usd"]

        assert total("concept") > total("schematic") > total("detailed") > total("tender")

    def test_parallel_crews_shorten_the_programme(self, tool_client, lead) -> None:
        def weeks(crews: int) -> float:
            return tool_client.call(
                "estimate_cost_schedule",
                {
                    "scope_items": [{"item": "structural_steel_frame", "quantity": 200}],
                    "parallel_crews": crews,
                },
                principal=lead,
            ).result["estimated_duration_weeks"]

        assert weeks(1) > weeks(4)

    def test_expediting_costs_more_and_takes_less_time(self, tool_client, lead) -> None:
        def run(expedited: bool) -> dict:
            return tool_client.call(
                "estimate_cost_schedule",
                {
                    "scope_items": [{"item": "permit_package_preparation", "quantity": 1}],
                    "expedited": expedited,
                },
                principal=lead,
            ).result

        normal, fast = run(False), run(True)
        assert fast["total_cost_usd"] > normal["total_cost_usd"]
        assert fast["estimated_duration_weeks"] < normal["estimated_duration_weeks"]

    def test_unknown_scope_item_is_rejected_by_the_schema(self, tool_client, lead) -> None:
        with pytest.raises(ToolValidationError):
            tool_client.call(
                "estimate_cost_schedule",
                {"scope_items": [{"item": "antigravity_plating", "quantity": 1}]},
                principal=lead,
            )

    def test_rate_card_is_complete(self) -> None:
        assert len(SCOPE_ITEMS) >= 8


class TestKnowledgeTool:
    def test_search_is_scoped_to_the_calling_principal(self, tool_client, lead, contractor) -> None:
        query = {"query": "billable rate for a principal engineer", "top_k": 5}
        as_lead = tool_client.call("search_project_knowledge", query, principal=lead)
        as_contractor = tool_client.call("search_project_knowledge", query, principal=contractor)
        lead_docs = {r["doc_id"] for r in as_lead.result["results"]}
        contractor_docs = {r["doc_id"] for r in as_contractor.result["results"]}
        assert "ENG-030" in lead_docs
        assert "ENG-030" not in contractor_docs

    def test_permission_scope_is_reported_from_the_principal(self, tool_client, globex) -> None:
        result = tool_client.call(
            "search_project_knowledge", {"query": "inspection sequence"}, principal=globex
        )
        scope = result.result["permission_scope"]
        assert scope["tenant_id"] == "globex-construction"
        assert scope["role"] == "permitting_officer"

    def test_arguments_cannot_widen_visibility(self, tool_client, contractor) -> None:
        # There is deliberately no tenant/group argument on the schema, so a
        # caller cannot ask for another tenant's documents.
        schema = tool_client.registry.get("search_project_knowledge").input_schema
        assert set(schema["properties"]) == {"query", "domain", "top_k"}
        result = tool_client.call(
            "search_project_knowledge", {"query": "permit submittal"}, principal=contractor
        )
        assert all(
            r["doc_id"].startswith(("ARCH", "ENG", "SOP-0"))
            for r in result.result["results"]
        )

    def test_document_listing_respects_acls(self, tool_client, lead, contractor) -> None:
        lead_docs = tool_client.call(
            "list_available_documents", {}, principal=lead
        ).result["document_count"]
        contractor_docs = tool_client.call(
            "list_available_documents", {}, principal=contractor
        ).result["document_count"]
        assert lead_docs > contractor_docs

    def test_missing_retriever_fails_with_a_clear_error(self, lead) -> None:
        registry = build_registry()
        result = registry.call(
            "search_project_knowledge",
            {"query": "anything at all"},
            ToolContext(principal=lead, services={}),
        )
        assert not result.ok
        assert "retriever" in result.error


# --- Transports -------------------------------------------------------------


class TestMcpStdioTransport:
    """Exercises the real MCP server over JSON-RPC stdio.

    Slow by nature (process start-up plus corpus ingest in the child), so these
    are few and deliberate -- their job is to prove the protocol path works and
    agrees with the in-process path, not to re-test every handler.
    """

    @pytest.fixture
    def stdio_client(self, retriever):
        from nexus.mcp_layer.client import ToolClient

        return ToolClient(
            services={"retriever": retriever},
            transport="mcp-stdio",
            api_key="nexus-demo-globex-permit",
        )

    def test_tools_list_over_jsonrpc(self, stdio_client) -> None:
        import anyio

        tools = anyio.run(stdio_client.list_tools_over_mcp, "nexus-demo-globex-permit")
        names = {t["name"] for t in tools}
        assert "lookup_building_code" in names
        assert all(t["server"] == "nexus-enterprise-tools" for t in tools)
        risks = {t["name"]: t["meta"].get("riskTier") for t in tools}
        assert risks["submit_permit_application"] == "high"

    def test_tool_call_over_jsonrpc(self, stdio_client, globex) -> None:
        result = stdio_client.call(
            "lookup_building_code",
            {"jurisdiction": "travis-county-tx", "topic": "setbacks"},
            principal=globex,
        )
        assert result.ok, result.error
        assert "10 ft" in result.result["requirement"]

    def test_both_transports_agree(self, stdio_client, tool_client, globex) -> None:
        args = {
            "scope_items": [{"item": "site_works", "quantity": 500}],
            "design_stage": "detailed",
        }
        in_process = tool_client.call("estimate_cost_schedule", args, principal=globex)
        over_mcp = stdio_client.call("estimate_cost_schedule", args, principal=globex)
        assert in_process.ok and over_mcp.ok
        assert in_process.result == over_mcp.result

    def test_acl_is_enforced_inside_the_server_process(self, stdio_client, globex) -> None:
        result = stdio_client.call(
            "search_project_knowledge",
            {"query": "lateral system drift limit Risk Category"},
            principal=globex,
        )
        assert result.ok, result.error
        docs = {r["doc_id"] for r in result.result["results"]}
        assert docs, "globex must still see its own documents"
        assert not any(d.startswith(("ARCH", "ENG")) for d in docs)

    def test_stdio_without_an_api_key_fails_clearly(self, retriever, globex) -> None:
        from nexus.mcp_layer.client import ToolClient

        client = ToolClient(services={"retriever": retriever}, transport="mcp-stdio")
        result = client.call("lookup_building_code", {}, principal=globex)
        assert not result.ok
        assert "api_key" in result.error
