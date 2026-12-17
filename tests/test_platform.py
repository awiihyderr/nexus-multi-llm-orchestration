"""Platform concerns: config, tenancy, persistence, connectors and observability."""

from __future__ import annotations

import pytest

from nexus.config import RISK_ORDER, Settings, get_settings
from nexus.connectors.base import DocumentConnector
from nexus.connectors.m365_graph_mock import (
    M365GraphMockConnector,
    acl_from_role_assignments,
    role_assignments_from_acl,
)
from nexus.connectors.sharepoint_mock import SharePointMockConnector
from nexus.errors import (
    AuthenticationError,
    NexusError,
    PermissionDeniedError,
    QuotaExceededError,
    RetrievalError,
    TenantNotFoundError,
)
from nexus.observability.metrics import MetricsRegistry
from nexus.observability.tracing import new_trace, span, trace_scope
from nexus.persistence.repositories import (
    JobRepository,
    TenantRepository,
    UsageLedger,
    hash_api_key,
)
from nexus.schemas.llm import TokenUsage
from nexus.schemas.rag import DocumentACL
from tests.conftest import CORPUS_DIR

# --- Configuration ----------------------------------------------------------


class TestSettings:
    def test_test_environment_is_offline_and_capped(self, settings: Settings) -> None:
        assert settings.mock_llm is True
        assert settings.live_mode is False
        assert settings.global_budget_usd == 1.00
        assert settings.max_output_tokens_hard_cap == 512

    def test_token_clamping(self, settings: Settings) -> None:
        assert settings.clamp_output_tokens(99_999) == 512
        assert settings.clamp_output_tokens(None) == settings.default_max_output_tokens
        assert settings.clamp_output_tokens(0) == 1
        assert settings.clamp_output_tokens(-5) == 1

    def test_risk_threshold_comparison(self, settings: Settings) -> None:
        assert settings.requires_approval("high")
        assert settings.requires_approval("critical")
        assert not settings.requires_approval("medium")
        assert not settings.requires_approval("low")
        assert not settings.requires_approval("nonsense-tier")

    def test_risk_order_is_total(self) -> None:
        assert RISK_ORDER["low"] < RISK_ORDER["medium"] < RISK_ORDER["high"] < RISK_ORDER["critical"]

    def test_settings_are_frozen(self, settings: Settings) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            settings.global_budget_usd = 99.0  # type: ignore[misc]

    def test_singleton_is_shared(self) -> None:
        assert get_settings() is get_settings()

    def test_invalid_hybrid_weight_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            Settings(HYBRID_DENSE_WEIGHT=1.5)  # type: ignore[call-arg]

    def test_invalid_log_level_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            Settings(LOG_LEVEL="CHATTY")  # type: ignore[call-arg]


# --- Errors -----------------------------------------------------------------


class TestErrorContract:
    def test_every_error_carries_a_code_and_status(self) -> None:
        for cls in (AuthenticationError, PermissionDeniedError, QuotaExceededError):
            error = cls("boom", extra=1)
            assert error.code
            assert 400 <= error.http_status < 600
            envelope = error.to_dict()["error"]
            assert envelope["code"] == error.code
            assert envelope["details"]["extra"] == 1

    def test_all_errors_share_a_base(self) -> None:
        assert issubclass(PermissionDeniedError, NexusError)


# --- Tenancy ----------------------------------------------------------------


class TestTenancy:
    def test_demo_keys_resolve_to_distinct_principals(self, tenancy) -> None:
        lead = tenancy.authenticate("nexus-demo-acme-lead")
        globex = tenancy.authenticate("nexus-demo-globex-permit")
        assert lead.tenant_id != globex.tenant_id
        assert lead.role == "eng-lead"
        assert globex.role == "permitting_officer"

    def test_unknown_key_is_rejected(self, tenancy) -> None:
        with pytest.raises(AuthenticationError):
            tenancy.authenticate("not-a-real-key")

    def test_missing_key_is_rejected(self, tenancy) -> None:
        with pytest.raises(AuthenticationError):
            tenancy.authenticate(None)

    def test_api_keys_are_stored_only_as_digests(self, db) -> None:
        rows = db.query_all("SELECT key_hash FROM api_keys")
        hashes = {r["key_hash"] for r in rows}
        assert "nexus-demo-acme-lead" not in hashes
        assert hash_api_key("nexus-demo-acme-lead") in hashes

    def test_scope_checks(self, tenancy) -> None:
        lead = tenancy.authenticate("nexus-demo-acme-lead")
        contractor = tenancy.authenticate("nexus-demo-acme-contractor")
        tenancy.require_scope(lead, "approvals:decide")
        with pytest.raises(PermissionDeniedError):
            tenancy.require_scope(contractor, "approvals:decide")

    def test_admin_wildcard_satisfies_any_scope(self, tenancy) -> None:
        admin = tenancy.authenticate("nexus-demo-admin")
        tenancy.require_scope(admin, "anything:at:all")

    def test_unknown_tenant_lookup_raises(self, db) -> None:
        with pytest.raises(TenantNotFoundError):
            TenantRepository(db).get("no-such-tenant")

    def test_deactivated_tenant_is_refused(self, db, tenancy) -> None:
        repo = TenantRepository(db)
        original = repo.get("globex-construction")
        repo.upsert(original.model_copy(update={"active": False}))
        try:
            with pytest.raises(PermissionDeniedError):
                tenancy.authenticate("nexus-demo-globex-permit")
        finally:
            repo.upsert(original)

    def test_quota_snapshot_reports_utilisation(self, tenancy, db) -> None:
        UsageLedger(db).record(
            tenant_id="globex-construction",
            model_id="openai/gpt-4o-mini",
            usage=TokenUsage(total_tokens=100, estimated_cost_usd=0.05),
            source="live",
            latency_ms=100.0,
        )
        snapshot = tenancy.quota_snapshot("globex-construction")
        assert snapshot["budget_usd"] == 0.10
        assert snapshot["spent_usd"] == pytest.approx(0.05)
        assert snapshot["remaining_usd"] == pytest.approx(0.05)
        assert snapshot["utilisation_pct"] == pytest.approx(50.0)

    def test_rate_quota_is_enforced(self, tenancy, db) -> None:
        principal = tenancy.authenticate("nexus-demo-globex-permit")
        repo = TenantRepository(db)
        original = repo.get("globex-construction")
        repo.upsert(original.model_copy(update={"rpm_quota": 2}))
        try:
            ledger = UsageLedger(db)
            for _ in range(2):
                ledger.record(
                    tenant_id="globex-construction",
                    model_id="m",
                    usage=TokenUsage(),
                    source="mock",
                    latency_ms=1.0,
                )
            with pytest.raises(QuotaExceededError):
                tenancy.enforce_rate_quota(principal)
        finally:
            repo.upsert(original)

    def test_tenant_budgets_are_independent(self, db) -> None:
        ledger = UsageLedger(db)
        ledger.record(
            tenant_id="acme-engineering",
            model_id="m",
            usage=TokenUsage(total_tokens=10, estimated_cost_usd=0.02),
            source="live",
            latency_ms=1.0,
        )
        assert ledger.tenant_spend_usd("acme-engineering") == pytest.approx(0.02)
        assert ledger.tenant_spend_usd("globex-construction") == 0.0
        assert ledger.global_spend_usd() == pytest.approx(0.02)


# --- Persistence ------------------------------------------------------------


class TestPersistence:
    def test_schema_is_versioned(self, db) -> None:
        assert db.scalar("SELECT value FROM schema_meta WHERE key='version'") == "1"

    def test_ledger_separates_billable_from_free_sources(self, db) -> None:
        ledger = UsageLedger(db)
        ledger.record(
            tenant_id="acme-engineering", model_id="free:m",
            usage=TokenUsage(total_tokens=10), source="mock", latency_ms=1.0,
        )
        ledger.record(
            tenant_id="acme-engineering", model_id="paid:m",
            usage=TokenUsage(total_tokens=20, estimated_cost_usd=0.004),
            source="live", latency_ms=1.0,
        )
        summary = ledger.summary("acme-engineering")
        assert summary["by_source"]["mock"]["cost_usd"] == 0.0
        assert summary["by_source"]["live"]["cost_usd"] == pytest.approx(0.004)
        assert ledger.live_spend_usd() == pytest.approx(0.004)

    def test_job_lifecycle(self, db) -> None:
        jobs = JobRepository(db)
        job_id = jobs.create(tenant_id="acme-engineering", kind="agent_run", payload={"q": 1})
        assert jobs.get(job_id, "acme-engineering")["status"] == "queued"
        jobs.mark_running(job_id)
        assert jobs.get(job_id, "acme-engineering")["status"] == "running"
        jobs.mark_done(job_id, {"ok": True})
        done = jobs.get(job_id, "acme-engineering")
        assert done["status"] == "succeeded"
        assert done["result"]["ok"] is True

    def test_failed_job_records_its_error(self, db) -> None:
        jobs = JobRepository(db)
        job_id = jobs.create(tenant_id="acme-engineering", kind="k", payload={})
        jobs.mark_failed(job_id, "RuntimeError: nope")
        assert "RuntimeError" in jobs.get(job_id, "acme-engineering")["error"]

    def test_jobs_are_tenant_scoped(self, db) -> None:
        jobs = JobRepository(db)
        job_id = jobs.create(tenant_id="acme-engineering", kind="k", payload={})
        assert jobs.get(job_id, "globex-construction") is None

    def test_truncate_preserves_tenancy(self, db) -> None:
        db.truncate_all()
        assert TenantRepository(db).list_all()
        assert db.scalar("SELECT COUNT(*) FROM usage_ledger") == 0


# --- Connectors -------------------------------------------------------------


class TestSharePointMockConnector:
    @pytest.fixture
    def connector(self) -> SharePointMockConnector:
        return SharePointMockConnector(CORPUS_DIR)

    def test_satisfies_the_connector_protocol(self, connector) -> None:
        assert isinstance(connector, DocumentConnector)

    def test_health_reports_inventory_and_mock_mode(self, connector) -> None:
        health = connector.health()
        assert health["status"] == "ready"
        assert health["documents"] == 10
        assert "no external Microsoft 365" in health["mode"]
        assert health["supports"]["delete_document"] is False

    def test_listing_is_tenant_scoped(self, connector) -> None:
        acme = {m.doc_id for m in connector.list_documents(tenant_id="acme-engineering")}
        globex = {m.doc_id for m in connector.list_documents(tenant_id="globex-construction")}
        assert acme.isdisjoint(globex)
        assert "ENG-030" in acme
        assert "PERM-101" in globex

    def test_domain_filter(self, connector) -> None:
        docs = connector.list_documents(tenant_id="globex-construction", domain="permitting")
        assert {m.doc_id for m in docs} == {"PERM-101", "PERM-115"}

    def test_cross_tenant_fetch_is_denied_not_hidden(self, connector) -> None:
        with pytest.raises(PermissionDeniedError):
            connector.fetch_document(tenant_id="acme-engineering", doc_id="PERM-101")

    def test_missing_document_is_a_retrieval_error(self, connector) -> None:
        with pytest.raises(RetrievalError):
            connector.fetch_document(tenant_id="acme-engineering", doc_id="NOPE-001")

    def test_permissions_come_from_the_library(self, connector) -> None:
        acl = connector.get_permissions(tenant_id="acme-engineering", doc_id="ENG-030")
        assert acl.classification == "restricted"
        assert acl.allowed_groups == ["eng-leadership"]

    def test_write_creates_a_new_version_and_retains_the_old(self, connector) -> None:
        before = connector.list_versions(tenant_id="acme-engineering", doc_id="SOP-022")
        receipt = connector.write_document(
            tenant_id="acme-engineering",
            doc_id="SOP-022",
            body="# SOP-022 revised\n\nNew requirement text.",
            author="usr_acme_lead",
            change_note="Added citation requirement",
        )
        after = connector.list_versions(tenant_id="acme-engineering", doc_id="SOP-022")
        assert receipt.previous_version == before[0].version
        assert receipt.new_version != receipt.previous_version
        assert len(after) == len(before) + 1
        assert sum(1 for v in after if v.is_current) == 1
        assert after[0].version == receipt.new_version
        # The superseded version is retained, never deleted.
        assert receipt.previous_version in {v.version for v in after}

    def test_version_numbers_increment_the_minor_component(self, connector) -> None:
        receipt = connector.write_document(
            tenant_id="acme-engineering", doc_id="ARCH-002",
            body="x" * 60, author="u", change_note="n",
        )
        assert receipt.previous_version == "v2.4"
        assert receipt.new_version == "v2.5"

    def test_cross_tenant_write_is_denied(self, connector) -> None:
        with pytest.raises(PermissionDeniedError):
            connector.write_document(
                tenant_id="acme-engineering", doc_id="PERM-101",
                body="x" * 60, author="u",
            )

    def test_reload_discards_in_memory_writes(self, connector) -> None:
        connector.write_document(
            tenant_id="acme-engineering", doc_id="ARCH-001",
            body="y" * 60, author="u",
        )
        connector.load()
        versions = connector.list_versions(tenant_id="acme-engineering", doc_id="ARCH-001")
        assert len(versions) == 1
        assert versions[0].version == "v3.1"


class TestGraphFacade:
    @pytest.fixture
    def graph(self) -> M365GraphMockConnector:
        return M365GraphMockConnector(SharePointMockConnector(CORPUS_DIR))

    def test_drive_items_use_the_graph_envelope(self, graph) -> None:
        payload = graph.list_drive_items(tenant_id="globex-construction")
        assert payload["@odata.count"] == 3
        item = payload["value"][0]
        assert item["id"].startswith("01")
        assert item["listItem"]["fields"]["DocumentId"]
        assert item["sensitivityLabel"]["displayName"] in {
            "public", "internal", "confidential", "restricted"
        }

    def test_versions_mirror_driveitem_versions(self, graph) -> None:
        payload = graph.list_item_versions(tenant_id="acme-engineering", doc_id="SOP-014")
        assert payload["value"][0]["publication"]["level"] == "published"
        assert payload["value"][0]["lastModifiedBy"]["user"]["displayName"]

    def test_permissions_render_as_role_assignments(self, graph) -> None:
        payload = graph.list_item_permissions(
            tenant_id="globex-construction", doc_id="PERM-115"
        )
        groups = {a["grantedToV2"]["group"]["displayName"] for a in payload["value"]}
        assert groups == {"gx-permitting", "gx-field"}
        assert payload["mappedAcl"]["tenant_id"] == "globex-construction"

    def test_acl_mapping_round_trips(self) -> None:
        original = DocumentACL(
            tenant_id="t1",
            allowed_groups=["eng-all", "eng-structural"],
            allowed_roles=["engineer"],
            classification="internal",
        )
        assignments = role_assignments_from_acl(original)
        mapped = acl_from_role_assignments(
            tenant_id="t1", role_assignments=assignments, sensitivity_label_id=None
        )
        assert mapped.allowed_groups == original.allowed_groups
        assert mapped.tenant_id == "t1"

    def test_unknown_role_definition_grants_nothing(self) -> None:
        mapped = acl_from_role_assignments(
            tenant_id="t1",
            role_assignments=[
                {"roleDefinition": "superuser", "grantedToV2": {"group": {"displayName": "g"}}}
            ],
        )
        assert mapped.allowed_roles == []

    def test_unknown_sensitivity_label_fails_closed(self) -> None:
        mapped = acl_from_role_assignments(
            tenant_id="t1", role_assignments=[], sensitivity_label_id="unknown-guid"
        )
        assert mapped.classification == "restricted"

    def test_graph_write_returns_a_receipt(self, graph) -> None:
        payload = graph.upload_item_content(
            tenant_id="acme-engineering",
            doc_id="SOP-022",
            content="# revised\n\nbody text that is long enough to persist",
            author="usr_acme_lead",
            change_note="via graph facade",
        )
        assert payload["@nexus.receipt"]["new_version"] != "v2.1"
        assert payload["publication"]["level"] == "published"

    def test_health_declares_the_mock_boundary(self, graph) -> None:
        health = graph.health()
        assert "no Microsoft 365" in health["mode"]
        assert health["entra_groups_mapped"] > 0


# --- Observability ----------------------------------------------------------


class TestTracing:
    def test_spans_nest_under_the_ambient_trace(self) -> None:
        ctx = new_trace(tenant_id="t1")
        with trace_scope(ctx), span("outer", kind="demo"), span("inner"):
            pass
        assert [s.name for s in ctx.spans] == ["outer", "inner"]
        assert ctx.spans[1].parent_id == ctx.spans[0].span_id
        assert ctx.spans[0].attributes["kind"] == "demo"

    def test_span_durations_are_recorded(self) -> None:
        ctx = new_trace()
        with trace_scope(ctx), span("work"):
            pass
        assert ctx.spans[0].duration_ms >= 0
        assert ctx.spans[0].status == "ok"

    def test_exceptions_annotate_the_span_and_propagate(self) -> None:
        ctx = new_trace()
        with trace_scope(ctx), pytest.raises(ValueError), span("boom"):
            raise ValueError("kaboom")
        assert ctx.spans[0].status == "error"
        assert ctx.spans[0].attributes["error_type"] == "ValueError"

    def test_spans_outside_a_trace_are_harmless(self) -> None:
        with span("orphan"):
            pass  # must not raise

    def test_log_fields_carry_correlation_ids(self) -> None:
        ctx = new_trace(tenant_id="t1", user_id="u1")
        fields = ctx.log_fields()
        assert fields["trace_id"] == ctx.trace_id
        assert fields["request_id"] == ctx.request_id
        assert fields["tenant_id"] == "t1"

    def test_trace_scope_is_restored_on_exit(self) -> None:
        from nexus.observability.tracing import current_trace

        assert current_trace() is None
        ctx = new_trace()
        with trace_scope(ctx):
            assert current_trace() is ctx
        assert current_trace() is None


class TestMetrics:
    def test_counters_accumulate_per_label_set(self) -> None:
        registry = MetricsRegistry()
        registry.increment("calls", model="a")
        registry.increment("calls", model="a")
        registry.increment("calls", model="b")
        counters = registry.snapshot()["counters"]
        assert counters["calls{model=a}"] == 2
        assert counters["calls{model=b}"] == 1

    def test_histogram_summary_statistics(self) -> None:
        registry = MetricsRegistry()
        for value in (10, 20, 30, 40, 50):
            registry.observe("latency", value)
        summary = registry.snapshot()["histograms"]["latency"]
        assert summary["count"] == 5
        assert summary["avg"] == 30
        assert summary["min"] == 10
        assert summary["max"] == 50
        assert summary["p95"] == 50

    def test_empty_histogram_is_safe(self) -> None:
        registry = MetricsRegistry()
        registry.observe("x", 1.0)
        registry.reset()
        assert registry.snapshot() == {"counters": {}, "histograms": {}}
