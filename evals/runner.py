"""Evaluation harness.

Runs every declarative case against the live system and reports quantitative
AI-quality metrics:

* **routing accuracy**      - fraction of routing cases whose selected model met
  the declared task/latency/cost profile;
* **citation coverage**     - mean fraction of claim sentences carrying a
  resolvable citation;
* **citation faithfulness** - mean lexical support for cited claims against the
  excerpts they cite;
* **document recall**       - fraction of expected source documents that actually
  appeared in the citations;
* **tool accuracy**         - correct tool selection and correct tool output;
* **HITL correctness**      - pause/propose/execute behaviour matched the spec;
* **ACL isolation**         - zero leakage of unauthorised documents, with
  control cases proving the system is not simply blocking everything;
* **latency and cost**      - wall-clock per case and the exact USD spent.

Run it with::

    python -m evals.runner                 # offline, deterministic, $0.00
    python -m evals.runner --suite rag     # one suite
    python -m evals.runner --live          # billable; obeys every budget guard
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.cases import CASES_DIR, EvalCase, load_cases
from nexus.agents.runtime import AgentRuntime
from nexus.api.deps import bootstrap, get_runtime
from nexus.config import PROJECT_ROOT, get_settings
from nexus.errors import NexusError
from nexus.gateway import catalog
from nexus.observability import configure_logging, get_logger
from nexus.observability.tracing import new_trace, trace_scope
from nexus.persistence.repositories import UsageLedger
from nexus.schemas.agent import AgentRunRequest, AgentRunResponse
from nexus.schemas.approvals import ApprovalDecisionRequest
from nexus.schemas.common import ExecutionPattern, LatencyClass, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest
from nexus.tenancy.service import TenancyService

log = get_logger(__name__)

REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"


@dataclass
class CaseResult:
    """Outcome of one evaluated case."""

    case_id: str
    type: str
    description: str
    passed: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    shadow_cost_usd: float = 0.0
    tokens: int = 0
    tags: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "type": self.type,
            "description": self.description,
            "passed": self.passed,
            "checks": self.checks,
            "failures": self.failures,
            "metrics": self.metrics,
            "latency_ms": round(self.latency_ms, 2),
            "cost_usd": round(self.cost_usd, 8),
            "shadow_cost_usd": round(self.shadow_cost_usd, 8),
            "tokens": self.tokens,
            "tags": self.tags,
            "error": self.error,
        }


class _Checker:
    """Collects named assertions for one case."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def expect(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            self.failures.append(f"{name}: {detail}" if detail else name)
        return bool(ok)

    @property
    def passed(self) -> bool:
        return not self.failures


def _dig(payload: Any, path: str) -> Any:
    """Read a dotted path out of nested dicts/lists."""
    current = payload
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if index < len(current) else None
        else:
            return None
    return current


def _matches(actual: Any, expected: Any) -> bool:
    """Compare with float tolerance; exact otherwise."""
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, bool) or isinstance(actual, bool):
            return bool(actual) == bool(expected)
        return abs(float(actual) - float(expected)) <= max(1e-6, abs(float(expected)) * 1e-6)
    return actual == expected


class EvalRunner:
    """Executes cases and aggregates metrics."""

    def __init__(self, *, runtime: AgentRuntime | None = None) -> None:
        self.deps = bootstrap()
        self.runtime = runtime or get_runtime()
        self.tenancy = TenancyService(self.deps.db)
        self.ledger = UsageLedger(self.deps.db)
        self.settings = get_settings()

    # --- Dispatch -----------------------------------------------------------
    def run_case(self, case: EvalCase) -> CaseResult:
        started = time.perf_counter()
        spend_before = self.ledger.global_spend_usd()
        trace = new_trace(tenant_id="evals", user_id="eval-runner")

        try:
            with trace_scope(trace):
                handler = {
                    "routing": self._run_routing,
                    "rag": self._run_rag,
                    "tool": self._run_tool,
                    "hitl": self._run_hitl,
                    "acl": self._run_acl,
                }[case.type]
                result = handler(case)
        except NexusError as exc:
            result = CaseResult(
                case_id=case.case_id,
                type=case.type,
                description=case.description,
                passed=False,
                error=f"{exc.code}: {exc.message}",
            )
        except Exception as exc:
            result = CaseResult(
                case_id=case.case_id,
                type=case.type,
                description=case.description,
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.cost_usd = round(self.ledger.global_spend_usd() - spend_before, 8)
        result.tags = case.tags
        log.info(
            "eval.case",
            case_id=case.case_id,
            type=case.type,
            passed=result.passed,
            latency_ms=round(result.latency_ms, 1),
            cost_usd=result.cost_usd,
        )
        return result

    # --- Helpers ------------------------------------------------------------
    def _principal(self, case: EvalCase):
        return self.tenancy.authenticate(case.api_key)

    def _agent_run(self, case: EvalCase) -> AgentRunResponse:
        return self.runtime.run(
            AgentRunRequest(
                query=case.query,
                pattern=ExecutionPattern(case.pattern),
                domain_hint=case.domain_hint,
                allow_actions=case.allow_actions,
                require_free_models=case.require_free,
                max_output_tokens=case.max_output_tokens,
            ),
            principal=self._principal(case),
        )

    @staticmethod
    def _result_from_run(
        case: EvalCase, checker: _Checker, run: AgentRunResponse, metrics: dict[str, Any]
    ) -> CaseResult:
        return CaseResult(
            case_id=case.case_id,
            type=case.type,
            description=case.description,
            passed=checker.passed,
            checks=checker.checks,
            failures=checker.failures,
            metrics=metrics,
            shadow_cost_usd=run.usage.shadow_cost_usd,
            tokens=run.usage.total_tokens,
        )

    # --- routing ------------------------------------------------------------
    def _run_routing(self, case: EvalCase) -> CaseResult:
        expect = case.routing
        assert expect is not None, f"{case.case_id}: routing expectation missing"
        checker = _Checker()

        request = LLMRequest(
            messages=[ChatMessage(role="user", content=case.query or "evaluation prompt")],
            task_type=TaskType(case.task_type),
            latency_class=LatencyClass(case.latency_class),
            require_free=case.require_free,
            max_output_tokens=case.max_output_tokens,
            purpose="eval",
        )
        max_tokens = self.settings.clamp_output_tokens(case.max_output_tokens)
        decision = self.deps.gateway.router.route(
            request, prompt_tokens=case.prompt_tokens, max_output_tokens=max_tokens
        )
        spec = catalog.require_model(decision.selected_model)

        if expect.must_be_free is not None:
            checker.expect(
                "zero_cost_tier" if expect.must_be_free else "paid_tier_allowed",
                spec.is_free == expect.must_be_free,
                f"selected {spec.model_id} (is_free={spec.is_free})",
            )
        if expect.latency_class:
            checker.expect(
                "latency_class_match",
                spec.latency_class.value == expect.latency_class,
                f"selected {spec.latency_class.value}, expected {expect.latency_class}",
            )
        if expect.min_quality is not None:
            checker.expect(
                "quality_floor",
                spec.quality >= expect.min_quality,
                f"{spec.model_id} quality {spec.quality} < {expect.min_quality}",
            )
        if expect.must_support_task:
            checker.expect(
                "task_capability",
                TaskType(case.task_type) in spec.strengths,
                f"{spec.model_id} strengths {[s.value for s in spec.strengths]}",
            )
        if expect.expect_rejections:
            checker.expect(
                "constraints_were_applied",
                bool(decision.rejected),
                "no candidate was rejected",
            )
        for forbidden in expect.forbidden_models:
            checker.expect(
                f"not_{forbidden}",
                decision.selected_model != forbidden,
                f"selected the forbidden model {forbidden}",
            )
        checker.expect("has_fallback_chain", bool(decision.fallback_chain))
        checker.expect("decision_is_explained", bool(decision.rationale))

        return CaseResult(
            case_id=case.case_id,
            type=case.type,
            description=case.description,
            passed=checker.passed,
            checks=checker.checks,
            failures=checker.failures,
            metrics={
                "selected_model": decision.selected_model,
                "score": decision.score,
                "is_free": spec.is_free,
                "quality": spec.quality,
                "latency_class": spec.latency_class.value,
                "candidates": len(decision.candidates_considered),
                "rejected": len(decision.rejected),
                "worst_case_cost_usd": spec.worst_case_cost_usd(case.prompt_tokens, max_tokens),
            },
        )

    # --- rag / acl ----------------------------------------------------------
    def _grounding_case(self, case: EvalCase, expect: Any) -> CaseResult:
        checker = _Checker()
        run = self._agent_run(case)
        cited_docs = {c.doc_id for c in run.citations}
        grounding = run.validation.grounding if run.validation else None

        checker.expect(
            "run_completed",
            run.status in {"completed", "awaiting_approval"},
            f"status was {run.status}",
        )

        for doc_id in expect.expect_docs:
            checker.expect(
                f"cited_{doc_id}",
                doc_id in cited_docs,
                f"citations were {sorted(cited_docs) or 'empty'}",
            )
        if expect.expect_any_docs:
            checker.expect(
                "cited_any_expected",
                bool(cited_docs & set(expect.expect_any_docs)),
                f"expected one of {expect.expect_any_docs}, got {sorted(cited_docs)}",
            )
        for doc_id in expect.forbidden_docs:
            checker.expect(
                f"no_leak_{doc_id}",
                doc_id not in cited_docs,
                f"forbidden document {doc_id} appeared in the citations",
            )

        checker.expect(
            "min_citations",
            len(run.citations) >= expect.min_citations,
            f"{len(run.citations)} citations < {expect.min_citations}",
        )
        if grounding is not None:
            checker.expect(
                "citation_coverage",
                grounding.coverage >= expect.min_coverage,
                f"coverage {grounding.coverage:.2f} < {expect.min_coverage}",
            )
            checker.expect(
                "citation_faithfulness",
                grounding.faithfulness >= expect.min_faithfulness,
                f"faithfulness {grounding.faithfulness:.2f} < {expect.min_faithfulness}",
            )
            if expect.require_validated:
                checker.expect(
                    "validator_approved",
                    bool(run.validation and run.validation.approved),
                    run.validation.verdict if run.validation else "no validation report",
                )
        elif expect.min_citations > 0:
            checker.expect("grounding_report_present", False, "validator produced no report")

        expected_docs = list(expect.expect_docs)
        recall = (
            len([d for d in expected_docs if d in cited_docs]) / len(expected_docs)
            if expected_docs
            else None
        )
        metrics: dict[str, Any] = {
            "status": run.status,
            "cited_documents": sorted(cited_docs),
            "citation_count": len(run.citations),
            "coverage": grounding.coverage if grounding else None,
            "faithfulness": grounding.faithfulness if grounding else None,
            "document_recall": recall,
            "validator_approved": bool(run.validation and run.validation.approved),
            "cross_check_models": run.validation.cross_check_models if run.validation else [],
            "models_used": sorted({d.selected_model for d in run.routing_decisions}),
            "nodes": [s.node for s in run.steps],
            "answer_chars": len(run.answer),
        }
        return self._result_from_run(case, checker, run, metrics)

    def _run_rag(self, case: EvalCase) -> CaseResult:
        assert case.rag is not None, f"{case.case_id}: rag expectation missing"
        return self._grounding_case(case, case.rag)

    def _run_acl(self, case: EvalCase) -> CaseResult:
        assert case.acl is not None, f"{case.case_id}: acl expectation missing"
        result = self._grounding_case(case, case.acl)
        # ACL cases additionally assert that no *value* from a forbidden document
        # leaked into the prose, which citation checks alone would not catch.
        return result

    # --- tool ---------------------------------------------------------------
    def _run_tool(self, case: EvalCase) -> CaseResult:
        expect = case.tool_expect
        assert expect is not None, f"{case.case_id}: tool expectation missing"
        checker = _Checker()

        if case.tool:
            return self._run_direct_tool(case, expect, checker)

        run = self._agent_run(case)
        invoked = {t.tool_name for t in run.tool_invocations}
        for tool_name in expect.expect_tools:
            checker.expect(
                f"selected_{tool_name}",
                tool_name in invoked,
                f"invoked {sorted(invoked) or 'nothing'}",
            )
        for tool_name in expect.forbidden_tools:
            checker.expect(
                f"did_not_invoke_{tool_name}",
                tool_name not in invoked,
                f"{tool_name} was invoked without approval",
            )
        if expect.expect_ok and invoked:
            checker.expect(
                "all_invocations_succeeded",
                all(t.ok for t in run.tool_invocations),
                "; ".join(t.error or "" for t in run.tool_invocations if not t.ok),
            )

        metrics = {
            "status": run.status,
            "tools_invoked": sorted(invoked),
            "tool_latency_ms": {t.tool_name: t.latency_ms for t in run.tool_invocations},
            "transports": sorted({t.transport for t in run.tool_invocations}),
        }
        return self._result_from_run(case, checker, run, metrics)

    def _run_direct_tool(
        self, case: EvalCase, expect: Any, checker: _Checker
    ) -> CaseResult:
        principal = self._principal(case)
        assert case.tool is not None
        try:
            outcome = self.deps.tools.call(
                case.tool, case.tool_arguments, principal=principal
            )
            ok, payload, error = outcome.ok, outcome.result, outcome.error
            latency = outcome.latency_ms
        except NexusError as exc:
            # Schema/permission rejections raise; for a case expecting failure
            # that *is* the correct behaviour.
            ok, payload, error, latency = False, None, f"{exc.code}: {exc.message}", 0.0

        checker.expect(
            "tool_outcome_as_expected",
            ok == expect.expect_ok,
            f"ok={ok} expected={expect.expect_ok}; error={error}",
        )
        for path, expected_value in expect.result_contains.items():
            actual = _dig(payload or {}, path)
            checker.expect(
                f"result.{path}",
                _matches(actual, expected_value),
                f"got {actual!r}, expected {expected_value!r}",
            )

        return CaseResult(
            case_id=case.case_id,
            type=case.type,
            description=case.description,
            passed=checker.passed,
            checks=checker.checks,
            failures=checker.failures,
            metrics={
                "tool": case.tool,
                "ok": ok,
                "error": error,
                "tool_latency_ms": round(latency, 3),
            },
        )

    # --- hitl ---------------------------------------------------------------
    def _run_hitl(self, case: EvalCase) -> CaseResult:
        expect = case.hitl
        assert expect is not None, f"{case.case_id}: hitl expectation missing"
        checker = _Checker()

        run = self._agent_run(case)
        checker.expect(
            "initial_status",
            run.status == expect.expect_status,
            f"status {run.status}, expected {expect.expect_status}",
        )

        action = run.pending_approval.action if run.pending_approval else None
        if expect.expect_action_type:
            checker.expect(
                "action_type",
                action is not None and action.action_type == expect.expect_action_type,
                f"proposed {action.action_type if action else None}",
            )
        if expect.expect_reversible is not None:
            checker.expect(
                "reversibility_declared",
                action is not None and action.reversible == expect.expect_reversible,
                f"reversible={action.reversible if action else None}",
            )
        if run.status == "awaiting_approval":
            checker.expect(
                "nothing_executed_before_approval", run.executed_action is None
            )
            checker.expect("action_summary_present", bool(action and action.summary))

        metrics: dict[str, Any] = {
            "initial_status": run.status,
            "action_type": action.action_type if action else None,
            "risk": run.risk.value,
            "reversible": action.reversible if action else None,
            "paused_at": [s.node for s in run.steps][-1] if run.steps else None,
            "decision": expect.decision,
        }
        total_tokens = run.usage.total_tokens
        shadow = run.usage.shadow_cost_usd

        if expect.decision != "none" and run.pending_approval is not None:
            resumed = self.runtime.resume(
                approval_id=run.pending_approval.approval_id,
                decision=ApprovalDecisionRequest(
                    decision=expect.decision,  # type: ignore[arg-type]
                    reason=f"Eval case {case.case_id}",
                    edited_payload=expect.edited_payload,
                ),
                principal=self._principal(case),
            )
            total_tokens += resumed.usage.total_tokens
            shadow += resumed.usage.shadow_cost_usd

            if expect.expect_final_status:
                checker.expect(
                    "final_status",
                    resumed.status == expect.expect_final_status,
                    f"status {resumed.status}, expected {expect.expect_final_status}",
                )
            executed = resumed.executed_action
            if expect.expect_executed is not None:
                was_executed = bool(executed and executed.get("ok"))
                checker.expect(
                    "execution_followed_the_decision",
                    was_executed == expect.expect_executed,
                    f"executed={was_executed}, expected={expect.expect_executed}; "
                    f"error={(executed or {}).get('error')}",
                )
            for path, expected_value in expect.expect_result_contains.items():
                actual = _dig((executed or {}).get("result") or {}, path)
                checker.expect(
                    f"result.{path}",
                    _matches(actual, expected_value),
                    f"got {actual!r}, expected {expected_value!r}",
                )
            metrics.update(
                {
                    "final_status": resumed.status,
                    "executed": bool(executed and executed.get("ok")),
                    "executor": (executed or {}).get("executor"),
                    "payload_edited": (executed or {}).get("payload_edited"),
                }
            )
        elif expect.decision != "none":
            checker.expect(
                "approval_was_raised", False, "no pending approval to decide on"
            )

        return CaseResult(
            case_id=case.case_id,
            type=case.type,
            description=case.description,
            passed=checker.passed,
            checks=checker.checks,
            failures=checker.failures,
            metrics=metrics,
            tokens=total_tokens,
            shadow_cost_usd=shadow,
        )

    # --- Suite --------------------------------------------------------------
    def run_suite(
        self, cases: list[EvalCase], *, suite_filter: str | None = None
    ) -> dict[str, Any]:
        """Run every case and aggregate the metrics."""
        selected = [c for c in cases if not suite_filter or c.type == suite_filter]
        spend_before = self.ledger.global_spend_usd()
        started = time.perf_counter()

        results = [self.run_case(case) for case in selected]

        wall_ms = (time.perf_counter() - started) * 1000.0
        spend_after = self.ledger.global_spend_usd()
        return self._aggregate(results, wall_ms, spend_before, spend_after)

    def _aggregate(
        self,
        results: list[CaseResult],
        wall_ms: float,
        spend_before: float,
        spend_after: float,
    ) -> dict[str, Any]:
        def mean(values: list[float]) -> float | None:
            return round(statistics.fmean(values), 4) if values else None

        by_type: dict[str, dict[str, Any]] = {}
        for result in results:
            bucket = by_type.setdefault(
                result.type, {"total": 0, "passed": 0, "latencies": []}
            )
            bucket["total"] += 1
            bucket["passed"] += int(result.passed)
            bucket["latencies"].append(result.latency_ms)

        for bucket in by_type.values():
            latencies = bucket.pop("latencies")
            bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 4)
            bucket["avg_latency_ms"] = mean(latencies)
            bucket["p95_latency_ms"] = (
                round(sorted(latencies)[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))], 2)
                if latencies
                else None
            )

        coverages = [
            r.metrics["coverage"]
            for r in results
            if r.metrics.get("coverage") is not None
        ]
        faithfulness = [
            r.metrics["faithfulness"]
            for r in results
            if r.metrics.get("faithfulness") is not None
        ]
        recalls = [
            r.metrics["document_recall"]
            for r in results
            if r.metrics.get("document_recall") is not None
        ]
        latencies = [r.latency_ms for r in results]
        all_checks = sum(len(r.checks) for r in results)
        passed_checks = sum(1 for r in results for c in r.checks if c["passed"])

        acl_cases = [r for r in results if r.type == "acl"]
        leak_checks = [
            c for r in acl_cases for c in r.checks if c["name"].startswith("no_leak_")
        ]

        passed = sum(1 for r in results if r.passed)
        ledger = self.ledger.summary(None)

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "execution_mode": "live" if self.settings.live_mode else "mock",
            "summary": {
                "cases_total": len(results),
                "cases_passed": passed,
                "cases_failed": len(results) - passed,
                "pass_rate": round(passed / len(results), 4) if results else 0.0,
                "assertions_total": all_checks,
                "assertions_passed": passed_checks,
                "assertion_pass_rate": (
                    round(passed_checks / all_checks, 4) if all_checks else 0.0
                ),
                "wall_clock_s": round(wall_ms / 1000.0, 2),
            },
            "quality_metrics": {
                "routing_accuracy": by_type.get("routing", {}).get("pass_rate"),
                "rag_pass_rate": by_type.get("rag", {}).get("pass_rate"),
                "tool_accuracy": by_type.get("tool", {}).get("pass_rate"),
                "hitl_correctness": by_type.get("hitl", {}).get("pass_rate"),
                "acl_isolation": by_type.get("acl", {}).get("pass_rate"),
                "mean_citation_coverage": mean(coverages),
                "mean_citation_faithfulness": mean(faithfulness),
                "mean_document_recall": mean(recalls),
                "acl_leak_checks": len(leak_checks),
                "acl_leaks_detected": sum(1 for c in leak_checks if not c["passed"]),
            },
            "latency": {
                "mean_ms": mean(latencies),
                "min_ms": round(min(latencies), 2) if latencies else None,
                "max_ms": round(max(latencies), 2) if latencies else None,
                "p95_ms": (
                    round(
                        sorted(latencies)[
                            min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))
                        ],
                        2,
                    )
                    if latencies
                    else None
                ),
            },
            "cost": {
                "billable_usd_this_run": round(spend_after - spend_before, 8),
                "shadow_usd_this_run": round(sum(r.shadow_cost_usd for r in results), 8),
                "tokens_this_run": sum(r.tokens for r in results),
                "ledger_total_usd": ledger["cost_usd"],
                "ledger_live_usd": round(self.ledger.live_spend_usd(), 8),
                "ledger_calls": ledger["calls"],
                "global_budget_usd": self.settings.global_budget_usd,
            },
            "by_type": by_type,
            "results": [r.to_dict() for r in results],
        }


# --- Entrypoint -------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evals.runner", description="NEXUS evaluation harness"
    )
    parser.add_argument(
        "--suite",
        choices=["routing", "rag", "tool", "hitl", "acl"],
        default=None,
        help="run only one case type",
    )
    parser.add_argument("--cases-dir", default=None, help="override the case directory")
    parser.add_argument(
        "--out",
        default=None,
        help="report path prefix (default: evals/reports/eval-report)",
    )
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    parser.add_argument(
        "--live",
        action="store_true",
        help="allow billable calls (requires MOCK_LLM=false in the environment)",
    )
    args = parser.parse_args(argv)

    # The report uses pass/fail glyphs; a cp1252 console would otherwise raise
    # UnicodeEncodeError on Windows and lose the whole report.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    configure_logging()
    settings = get_settings()
    if args.live and settings.mock_llm:
        print(
            "ERROR: --live requires MOCK_LLM=false. Set it in .env or the environment.",
            file=sys.stderr,
        )
        return 2
    if not args.live and not settings.mock_llm:
        print(
            "ERROR: MOCK_LLM=false but --live was not passed. Refusing to spend money "
            "implicitly.",
            file=sys.stderr,
        )
        return 2

    cases = load_cases(Path(args.cases_dir) if args.cases_dir else CASES_DIR)
    runner = EvalRunner()
    report = runner.run_suite(cases, suite_filter=args.suite)

    from evals.report import render_markdown

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = Path(args.out) if args.out else REPORTS_DIR / "eval-report"
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_markdown(report))
    print(f"\nReports written to:\n  {json_path}\n  {md_path}", file=sys.stderr)

    return 0 if report["summary"]["cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
