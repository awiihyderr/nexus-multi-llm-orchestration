"""API surface: auth, health, routing, agent runs, approvals, tools and webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest

from tests.conftest import KEY_ADMIN, KEY_CONTRACTOR, KEY_GLOBEX, KEY_LEAD

READ_ONLY_QUERY = (
    "What lateral system and drift limit apply to a 24 m tall Risk Category II building?"
)
PERMIT_ACTION_QUERY = (
    "Submit the permit application for project TOWER-12 in Travis County "
    "and give me the review timeline."
)


def hdr(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


# --- Health & discovery -----------------------------------------------------


class TestHealth:
    def test_liveness(self, api_client) -> None:
        body = api_client.get("/health").json()
        assert body["status"] == "ok"
        assert body["version"]

    def test_readiness_checks_every_subsystem(self, api_client) -> None:
        response = api_client.get("/health/ready")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ready"
        for subsystem in ("database", "retrieval", "mcp_tools", "gateway", "connectors"):
            assert body["checks"][subsystem]["ok"] is True

    def test_readiness_reports_offline_mode_and_budget(self, api_client) -> None:
        gateway = api_client.get("/health/ready").json()["checks"]["gateway"]
        assert gateway["mode"] == "mock"
        assert gateway["budget"]["global_budget_usd"] == 1.0

    def test_model_catalog_is_public(self, api_client) -> None:
        body = api_client.get("/v1/models").json()
        assert body["count"] >= 8
        assert body["free_count"] >= 4
        for model in body["models"]:
            assert "prompt_usd_per_mtok" in model
            assert "latency_class" in model

    def test_openapi_schema_is_generated(self, api_client) -> None:
        schema = api_client.get("/openapi.json").json()
        assert schema["info"]["title"].startswith("NEXUS")
        assert "/v1/agents/run" in schema["paths"]

    def test_demo_ui_is_served(self, api_client) -> None:
        response = api_client.get("/")
        assert response.status_code == 200
        assert "NE" in response.text

    def test_correlation_headers_are_returned(self, api_client) -> None:
        headers = api_client.get("/health").headers
        assert headers["X-Request-ID"].startswith("req_")
        assert headers["X-Trace-ID"].startswith("trc_")
        assert float(headers["X-Response-Time-Ms"]) >= 0

    def test_inbound_request_id_is_honoured(self, api_client) -> None:
        response = api_client.get("/health", headers={"X-Request-ID": "req_from_upstream"})
        assert response.headers["X-Request-ID"] == "req_from_upstream"


# --- Authentication & authorisation ----------------------------------------


class TestAuth:
    def test_missing_key_is_401(self, api_client) -> None:
        response = api_client.post("/v1/agents/run", json={"query": READ_ONLY_QUERY})
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "authentication_failed"

    def test_unknown_key_is_401(self, api_client) -> None:
        response = api_client.post(
            "/v1/agents/run", json={"query": READ_ONLY_QUERY}, headers=hdr("bogus")
        )
        assert response.status_code == 401

    def test_missing_scope_is_403(self, api_client) -> None:
        # The contractor holds no approvals:read scope.
        response = api_client.get("/v1/approvals", headers=hdr(KEY_CONTRACTOR))
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "permission_denied"

    def test_admin_only_endpoint_rejects_non_admins(self, api_client) -> None:
        assert api_client.get("/v1/admin/tenants", headers=hdr(KEY_LEAD)).status_code == 403
        assert api_client.get("/v1/admin/tenants", headers=hdr(KEY_ADMIN)).status_code == 200

    def test_demo_keys_endpoint_lists_principals(self, api_client) -> None:
        body = api_client.get("/v1/admin/demo-keys").json()
        assert len(body["keys"]) == 5
        assert {k["tenant_id"] for k in body["keys"]} == {
            "acme-engineering",
            "globex-construction",
        }


class TestValidation:
    def test_short_query_is_422(self, api_client) -> None:
        response = api_client.post("/v1/agents/run", json={"query": "x"}, headers=hdr(KEY_LEAD))
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "request_validation_error"

    def test_unknown_pattern_is_422(self, api_client) -> None:
        response = api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "pattern": "telepathic"},
            headers=hdr(KEY_LEAD),
        )
        assert response.status_code == 422


# --- Gateway ----------------------------------------------------------------


class TestGatewayEndpoints:
    def test_route_preview_costs_nothing_and_explains_itself(self, api_client) -> None:
        body = api_client.post(
            "/v1/gateway/route",
            json={
                "prompt": "Classify this request",
                "task_type": "classification",
                "latency_class": "realtime",
            },
            headers=hdr(KEY_LEAD),
        ).json()
        assert body["decision"]["selected_model"]
        assert body["decision"]["rationale"]
        assert body["decision"]["fallback_chain"]
        # A preview is a pure scoring pass: it never calls a model, so the only
        # cost reported is the *hypothetical* worst case, which must stay inside
        # the per-request ceiling.
        assert body["estimates"]["worst_case_cost_usd"] <= body["estimates"][
            "request_ceiling_usd"
        ]

    def test_free_only_preview_rejects_paid_models(self, api_client) -> None:
        body = api_client.post(
            "/v1/gateway/route",
            json={"prompt": "Reason about this", "require_free": True},
            headers=hdr(KEY_LEAD),
        ).json()
        assert body["estimates"]["is_free_model"] is True
        assert body["decision"]["rejected"]

    @pytest.mark.parametrize(
        "pattern", ["independent", "parallel", "sequential", "collaborative"]
    )
    def test_each_pattern_runs_through_the_api(self, api_client, pattern: str) -> None:
        body = api_client.post(
            "/v1/gateway/complete",
            json={
                "prompt": "Summarise the drift limit requirements.",
                "pattern": pattern,
                "max_output_tokens": 128,
                "fanout": 2,
            },
            headers=hdr(KEY_LEAD),
        ).json()
        assert body["pattern"] == pattern
        assert body["responses"]
        assert body["aggregate_usage"]["estimated_cost_usd"] == 0.0
        assert all(r["source"] == "mock" for r in body["responses"])

    def test_parallel_uses_distinct_models(self, api_client) -> None:
        body = api_client.post(
            "/v1/gateway/complete",
            json={"prompt": "Explain the setback rules.", "pattern": "parallel", "fanout": 3},
            headers=hdr(KEY_LEAD),
        ).json()
        assert len(set(body["models_used"])) == 3

    def test_token_cap_is_enforced_server_side(self, api_client) -> None:
        body = api_client.post(
            "/v1/gateway/complete",
            json={"prompt": "Write at length about loads.", "max_output_tokens": 99_999},
            headers=hdr(KEY_LEAD),
        ).json()
        assert body["responses"][0]["usage"]["completion_tokens"] <= 512


# --- Retrieval --------------------------------------------------------------


class TestRagEndpoints:
    def test_search_exposes_per_retriever_scores(self, api_client) -> None:
        body = api_client.post(
            "/v1/rag/search",
            json={"query": "ASCE 7-22 Table 12.2-1 response modification", "top_k": 3},
            headers=hdr(KEY_LEAD),
        ).json()
        assert body["hit_count"] > 0
        top = body["hits"][0]
        assert top["scores"]["fused"] > 0
        assert "dense" in top["scores"] and "bm25" in top["scores"]
        assert top["retrievers"]
        assert body["permission_scope"]["tenant_id"] == "acme-engineering"

    def test_acl_filter_count_is_reported(self, api_client) -> None:
        body = api_client.post(
            "/v1/rag/search", json={"query": "drift limit"}, headers=hdr(KEY_CONTRACTOR)
        ).json()
        assert body["acl_filtered_chunks"] > 0

    def test_same_query_returns_different_evidence_per_role(self, api_client) -> None:
        payload = {"query": "billable rate for a principal engineer", "top_k": 5}
        as_lead = api_client.post("/v1/rag/search", json=payload, headers=hdr(KEY_LEAD)).json()
        as_contractor = api_client.post(
            "/v1/rag/search", json=payload, headers=hdr(KEY_CONTRACTOR)
        ).json()
        assert "ENG-030" in {h["doc_id"] for h in as_lead["hits"]}
        assert "ENG-030" not in {h["doc_id"] for h in as_contractor["hits"]}

    def test_cross_tenant_search_is_isolated(self, api_client) -> None:
        body = api_client.post(
            "/v1/rag/search",
            json={"query": "lateral system drift limit"},
            headers=hdr(KEY_GLOBEX),
        ).json()
        assert all(h["doc_id"].startswith(("PERM", "SOP-GX")) for h in body["hits"])

    def test_document_catalog_is_permission_filtered(self, api_client) -> None:
        lead = api_client.get("/v1/rag/documents", headers=hdr(KEY_LEAD)).json()
        contractor = api_client.get("/v1/rag/documents", headers=hdr(KEY_CONTRACTOR)).json()
        assert lead["visible_documents"] > contractor["visible_documents"]
        assert lead["total_documents_indexed"] == 10

    def test_version_history_is_exposed(self, api_client) -> None:
        body = api_client.get("/v1/rag/documents/ARCH-001/versions", headers=hdr(KEY_LEAD)).json()
        assert body["current_version"] == "v3.1"
        assert body["versions"][0]["is_current"] is True

    def test_version_history_denies_unauthorised_documents(self, api_client) -> None:
        response = api_client.get(
            "/v1/rag/documents/ENG-030/versions", headers=hdr(KEY_CONTRACTOR)
        )
        assert response.status_code == 403

    def test_version_history_denies_cross_tenant(self, api_client) -> None:
        response = api_client.get(
            "/v1/rag/documents/PERM-101/versions", headers=hdr(KEY_LEAD)
        )
        assert response.status_code == 403

    def test_index_stats(self, api_client) -> None:
        body = api_client.get("/v1/rag/index/stats", headers=hdr(KEY_LEAD)).json()
        assert body["dense"]["chunks"] == body["lexical"]["chunks"]
        assert body["documents"] == 10

    def test_connector_health_declares_the_mock_boundary(self, api_client) -> None:
        body = api_client.get("/v1/rag/connectors", headers=hdr(KEY_LEAD)).json()
        assert "no external Microsoft 365" in body["sharepoint_mock"]["mode"]
        assert "no Microsoft 365" in body["m365_graph_mock"]["mode"]


# --- Tools ------------------------------------------------------------------


class TestToolEndpoints:
    def test_listing_is_scope_filtered(self, api_client) -> None:
        lead = api_client.get("/v1/tools", headers=hdr(KEY_LEAD)).json()
        contractor = api_client.get("/v1/tools", headers=hdr(KEY_CONTRACTOR)).json()
        assert lead["visible_to_caller"] > contractor["visible_to_caller"]
        assert lead["total_registered"] == 5

    def test_schema_endpoint_reports_approval_requirement(self, api_client) -> None:
        body = api_client.get(
            "/v1/tools/submit_permit_application/schema", headers=hdr(KEY_LEAD)
        ).json()
        assert body["requires_human_approval"] is True
        assert body["annotations"]["riskTier"] == "high"

    def test_read_only_tool_can_be_called_directly(self, api_client) -> None:
        body = api_client.post(
            "/v1/tools/call",
            json={
                "tool": "lookup_building_code",
                "arguments": {"jurisdiction": "travis-county-tx", "topic": "setbacks"},
            },
            headers=hdr(KEY_GLOBEX),
        ).json()
        assert body["ok"] is True
        assert body["result"]["citation"]["doc_id"] == "PERM-115"

    def test_mutating_tool_cannot_bypass_the_approval_gate(self, api_client) -> None:
        response = api_client.post(
            "/v1/tools/call",
            json={
                "tool": "submit_permit_application",
                "arguments": {
                    "project_ref": "X-1",
                    "jurisdiction": "travis-county-tx",
                    "declared_valuation_usd": 1000,
                },
            },
            headers=hdr(KEY_GLOBEX),
        )
        assert response.status_code == 409
        assert "approval gate" in response.json()["detail"]

    def test_invalid_arguments_are_422(self, api_client) -> None:
        response = api_client.post(
            "/v1/tools/call",
            json={
                "tool": "lookup_building_code",
                "arguments": {"jurisdiction": "atlantis", "topic": "setbacks"},
            },
            headers=hdr(KEY_GLOBEX),
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "tool_validation_error"

    def test_unknown_tool_is_404(self, api_client) -> None:
        response = api_client.post(
            "/v1/tools/call",
            json={"tool": "nope", "arguments": {}},
            headers=hdr(KEY_GLOBEX),
        )
        assert response.status_code == 404

    def test_tool_without_scope_is_403(self, api_client) -> None:
        response = api_client.post(
            "/v1/tools/call",
            json={"tool": "search_project_knowledge", "arguments": {"query": "drift limit"}},
            headers=hdr(KEY_CONTRACTOR),
        )
        assert response.status_code == 403


# --- Agent runs -------------------------------------------------------------


class TestAgentEndpoints:
    def test_graph_topology_is_introspectable(self, api_client) -> None:
        body = api_client.get("/v1/agents/graph", headers=hdr(KEY_LEAD)).json()
        assert body["interrupt_node"] == "approval_gate"
        assert len(body["nodes"]) == 11

    def test_read_only_run_returns_a_grounded_answer(self, api_client) -> None:
        body = api_client.post(
            "/v1/agents/run", json={"query": READ_ONLY_QUERY}, headers=hdr(KEY_LEAD)
        ).json()
        assert body["status"] == "completed"
        assert body["citations"]
        assert body["validation"]["approved"] is True
        assert body["usage"]["estimated_cost_usd"] == 0.0
        assert body["steps"]

    def test_run_history_is_recorded_and_fetchable(self, api_client) -> None:
        created = api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        ).json()
        listing = api_client.get("/v1/agents/runs", headers=hdr(KEY_LEAD)).json()
        assert any(r["run_id"] == created["run_id"] for r in listing["runs"])
        fetched = api_client.get(
            f"/v1/agents/runs/{created['run_id']}", headers=hdr(KEY_LEAD)
        ).json()
        assert fetched["status"] == "completed"

    def test_runs_are_tenant_scoped(self, api_client) -> None:
        created = api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        ).json()
        response = api_client.get(
            f"/v1/agents/runs/{created['run_id']}", headers=hdr(KEY_GLOBEX)
        )
        assert response.status_code == 404

    def test_thread_state_is_inspectable(self, api_client) -> None:
        created = api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        ).json()
        body = api_client.get(
            f"/v1/agents/threads/{created['thread_id']}", headers=hdr(KEY_LEAD)
        ).json()
        assert body["interrupted"] is False
        assert body["status"] == "completed"

    def test_async_run_completes_through_a_job(self, api_client) -> None:
        queued = api_client.post(
            "/v1/agents/run-async",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        )
        assert queued.status_code == 202
        job_id = queued.json()["job_id"]
        # TestClient runs BackgroundTasks before returning, so the job is done.
        job = api_client.get(f"/v1/agents/jobs/{job_id}", headers=hdr(KEY_LEAD)).json()
        assert job["status"] == "succeeded"
        assert job["result"]["status"] == "completed"


# --- Approvals --------------------------------------------------------------


class TestApprovalEndpoints:
    def _pause(self, api_client) -> dict:
        return api_client.post(
            "/v1/agents/run", json={"query": PERMIT_ACTION_QUERY}, headers=hdr(KEY_GLOBEX)
        ).json()

    def test_high_risk_run_pauses_and_lists_the_approval(self, api_client) -> None:
        run = self._pause(api_client)
        assert run["status"] == "awaiting_approval"
        approval_id = run["pending_approval"]["approval_id"]
        listing = api_client.get("/v1/approvals", headers=hdr(KEY_GLOBEX)).json()
        assert listing["count"] == 1
        assert listing["pending"][0]["approval_id"] == approval_id

    def test_approval_detail_is_fetchable(self, api_client) -> None:
        run = self._pause(api_client)
        body = api_client.get(
            f"/v1/approvals/{run['pending_approval']['approval_id']}", headers=hdr(KEY_GLOBEX)
        ).json()
        assert body["status"] == "pending"
        assert body["action"]["action_type"] == "submit_permit_application"

    def test_approving_resumes_and_executes(self, api_client) -> None:
        run = self._pause(api_client)
        resumed = api_client.post(
            f"/v1/approvals/{run['pending_approval']['approval_id']}/decision",
            json={"decision": "approve", "reason": "Verified."},
            headers=hdr(KEY_GLOBEX),
        ).json()
        assert resumed["status"] == "completed"
        assert resumed["executed_action"]["ok"] is True
        assert api_client.get("/v1/approvals", headers=hdr(KEY_GLOBEX)).json()["count"] == 0

    def test_rejecting_executes_nothing(self, api_client) -> None:
        run = self._pause(api_client)
        resumed = api_client.post(
            f"/v1/approvals/{run['pending_approval']['approval_id']}/reject?reason=Not+yet",
            headers=hdr(KEY_GLOBEX),
        ).json()
        assert resumed["status"] == "rejected"
        assert resumed["executed_action"] is None

    def test_editing_substitutes_the_payload(self, api_client) -> None:
        run = self._pause(api_client)
        resumed = api_client.post(
            f"/v1/approvals/{run['pending_approval']['approval_id']}/decision",
            json={
                "decision": "edit",
                "reason": "Revised valuation.",
                "edited_payload": {
                    "project_ref": "TOWER-12",
                    "jurisdiction": "travis-county-tx",
                    "declared_valuation_usd": 7_500_000,
                    "documents": [
                        "signed_application",
                        "construction_documents",
                        "structural_calculations",
                        "site_plan",
                    ],
                },
            },
            headers=hdr(KEY_GLOBEX),
        ).json()
        assert resumed["executed_action"]["result"]["declared_valuation_usd"] == 7_500_000

    def test_another_tenant_cannot_see_or_decide(self, api_client) -> None:
        run = self._pause(api_client)
        approval_id = run["pending_approval"]["approval_id"]
        assert (
            api_client.get(f"/v1/approvals/{approval_id}", headers=hdr(KEY_LEAD)).status_code
            == 404
        )
        assert (
            api_client.post(
                f"/v1/approvals/{approval_id}/decision",
                json={"decision": "approve"},
                headers=hdr(KEY_LEAD),
            ).status_code
            == 404
        )

    def test_deciding_twice_is_409(self, api_client) -> None:
        run = self._pause(api_client)
        approval_id = run["pending_approval"]["approval_id"]
        api_client.post(
            f"/v1/approvals/{approval_id}/approve", headers=hdr(KEY_GLOBEX)
        )
        again = api_client.post(
            f"/v1/approvals/{approval_id}/approve", headers=hdr(KEY_GLOBEX)
        )
        assert again.status_code == 409

    def test_thread_audit_trail(self, api_client) -> None:
        run = self._pause(api_client)
        api_client.post(
            f"/v1/approvals/{run['pending_approval']['approval_id']}/approve?reason=ok",
            headers=hdr(KEY_GLOBEX),
        )
        history = api_client.get(
            f"/v1/approvals/threads/{run['thread_id']}/history", headers=hdr(KEY_GLOBEX)
        ).json()
        assert history["count"] == 1
        record = history["approvals"][0]
        assert record["status"] == "approved"
        assert record["decided_by"]
        assert record["decided_at"]


# --- Admin / observability --------------------------------------------------


class TestAdminEndpoints:
    def test_usage_reflects_runs(self, api_client) -> None:
        api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        )
        usage = api_client.get("/v1/admin/usage", headers=hdr(KEY_LEAD)).json()
        assert usage["calls"] > 0
        assert usage["total_tokens"] > 0
        assert usage["cost_usd"] == 0.0
        assert usage["by_source"]["mock"]["calls"] > 0

    def test_usage_is_tenant_scoped(self, api_client) -> None:
        api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        )
        globex = api_client.get("/v1/admin/usage", headers=hdr(KEY_GLOBEX)).json()
        assert globex["tenant_id"] == "globex-construction"
        assert globex["calls"] == 0

    def test_budget_endpoint_shows_all_guards(self, api_client) -> None:
        body = api_client.get("/v1/admin/budget", headers=hdr(KEY_LEAD)).json()
        assert body["mode"] == "mock"
        assert body["global"]["global_budget_usd"] == 1.0
        assert body["tenant"]["budget_usd"] == 0.25
        assert body["limits"]["max_output_tokens_hard_cap"] == 512

    def test_quota_endpoint(self, api_client) -> None:
        body = api_client.get("/v1/admin/quota", headers=hdr(KEY_GLOBEX)).json()
        assert body["tenant_id"] == "globex-construction"
        assert body["budget_usd"] == 0.10
        assert body["rpm_quota"] == 30

    def test_global_usage_lists_every_tenant(self, api_client) -> None:
        body = api_client.get("/v1/admin/usage/global", headers=hdr(KEY_ADMIN)).json()
        assert set(body["by_tenant"]) == {"acme-engineering", "globex-construction"}

    def test_metrics_snapshot_has_counters_and_histograms(self, api_client) -> None:
        api_client.get("/health")
        body = api_client.get("/v1/admin/metrics", headers=hdr(KEY_LEAD)).json()
        assert "counters" in body and "histograms" in body
        assert any(k.startswith("http_requests_total") for k in body["counters"])

    def test_gateway_status(self, api_client) -> None:
        body = api_client.get("/v1/admin/gateway", headers=hdr(KEY_LEAD)).json()
        assert body["mode"] == "mock"
        assert body["free_models"]

    def test_events_are_recorded_per_tenant(self, api_client) -> None:
        api_client.post(
            "/v1/agents/run",
            json={"query": READ_ONLY_QUERY, "allow_actions": False},
            headers=hdr(KEY_LEAD),
        )
        body = api_client.get("/v1/admin/events", headers=hdr(KEY_LEAD)).json()
        assert any(e["event_type"] == "run.completed" for e in body["events"])


# --- Webhooks ---------------------------------------------------------------


class TestWebhooks:
    def test_event_is_accepted_and_recorded(self, api_client) -> None:
        response = api_client.post(
            "/v1/webhooks/events",
            json={
                "event_type": "document.updated",
                "source_system": "sharepoint_mock",
                "payload": {"doc_id": "ARCH-001"},
            },
            headers=hdr(KEY_LEAD),
        )
        assert response.status_code == 202
        body = response.json()
        assert body["accepted"] is True
        assert body["triggered_run"] is None

        events = api_client.get("/v1/admin/events", headers=hdr(KEY_LEAD)).json()
        assert any(e["event_type"] == "inbound.document.updated" for e in events["events"])

    def test_event_can_trigger_a_workflow(self, api_client) -> None:
        body = api_client.post(
            "/v1/webhooks/events",
            json={
                "event_type": "schedule.tick",
                "trigger_query": READ_ONLY_QUERY,
                "pattern": "independent",
            },
            headers=hdr(KEY_LEAD),
        ).json()
        triggered = body["triggered_run"]
        assert triggered["status"] in {"completed", "awaiting_approval"}
        assert triggered["run_id"]

        job = api_client.get(
            f"/v1/agents/jobs/{triggered['job_id']}", headers=hdr(KEY_LEAD)
        ).json()
        assert job["status"] == "succeeded"
        assert job["kind"] == "webhook:schedule.tick"

    def test_signature_is_skipped_when_no_secret_is_configured(self, api_client) -> None:
        body = api_client.post(
            "/v1/webhooks/events",
            json={"event_type": "ping"},
            headers=hdr(KEY_LEAD),
        ).json()
        assert body["signature"]["verified"] is False
        assert "not configured" in body["signature"]["reason"]

    def test_valid_signature_is_accepted(self, api_client, monkeypatch) -> None:
        monkeypatch.setenv("NEXUS_WEBHOOK_SECRET", "s3cret")
        payload = {"event_type": "permit.status_changed", "payload": {"status": "approved"}}
        raw = json.dumps(payload).encode()
        signature = hmac.new(b"s3cret", raw, hashlib.sha256).hexdigest()
        response = api_client.post(
            "/v1/webhooks/events",
            content=raw,
            headers={**hdr(KEY_LEAD), "X-Nexus-Signature": f"sha256={signature}"},
        )
        assert response.status_code == 202
        assert response.json()["signature"]["verified"] is True

    def test_invalid_signature_is_401(self, api_client, monkeypatch) -> None:
        monkeypatch.setenv("NEXUS_WEBHOOK_SECRET", "s3cret")
        response = api_client.post(
            "/v1/webhooks/events",
            json={"event_type": "ping"},
            headers={**hdr(KEY_LEAD), "X-Nexus-Signature": "sha256=deadbeef"},
        )
        assert response.status_code == 401

    def test_missing_signature_when_required_is_401(self, api_client, monkeypatch) -> None:
        monkeypatch.setenv("NEXUS_WEBHOOK_SECRET", "s3cret")
        response = api_client.post(
            "/v1/webhooks/events", json={"event_type": "ping"}, headers=hdr(KEY_LEAD)
        )
        assert response.status_code == 401

    def test_signature_recipe_is_documented(self, api_client) -> None:
        body = api_client.get("/v1/webhooks/signature-recipe").json()
        assert body["algorithm"].startswith("HMAC-SHA256")
        assert body["header"] == "X-Nexus-Signature"
