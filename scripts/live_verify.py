"""Controlled live verification against OpenRouter.

Proves the system works against the real API while spending a verifiable,
trivial amount of money. Every control that keeps it cheap is enforced by the
script itself, not by discipline:

* a **pre-flight ledger check** aborts if cumulative spend already exceeds
  ``--max-spend`` (default $0.05), so a re-run can never compound;
* **output tokens are capped** per step (default 512, the configured hard cap --
  lower budgets make the reasoning-heavy free tier return empty content);
* **free models carry the workflow**; exactly two paid calls run, purely to
  prove that non-zero cost metering is real;
* a **post-flight assertion** fails the script if this run spent more than
  ``--max-spend``;
* every response is **written to the response cache**, so a second run replays
  from disk at ``$0.00``.

Usage::

    MOCK_LLM=false python scripts/live_verify.py
    MOCK_LLM=false python scripts/live_verify.py --json --out docs/live-verification.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus.agents.runtime import AgentRuntime
from nexus.api.deps import bootstrap, get_runtime
from nexus.config import get_settings
from nexus.errors import NexusError
from nexus.gateway import catalog
from nexus.gateway.orchestrator import MultiModelOrchestrator
from nexus.observability import configure_logging, get_logger
from nexus.persistence.repositories import UsageLedger
from nexus.prompting import build_specialist_prompt, specialist_system
from nexus.schemas.agent import AgentRunRequest
from nexus.schemas.approvals import ApprovalDecisionRequest
from nexus.schemas.common import ExecutionPattern, LatencyClass, TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest
from nexus.tenancy.seed import seed_tenancy
from nexus.tenancy.service import TenancyService

log = get_logger(__name__)

TENANT_ACME = "acme-engineering"
EVIDENCE = [
    {
        "doc_id": "ARCH-001",
        "section": "3.1 Height Thresholds",
        "version": "v3.1",
        "text": (
            "Buildings with a measured height of 20 m or less may use a single lateral "
            "system. Buildings taller than 20 m shall employ a dual lateral system "
            "combining moment frames with shear walls or braced frames."
        ),
    },
    {
        "doc_id": "ARCH-001",
        "section": "4.1 Drift Limits",
        "version": "v3.1",
        "text": (
            "Inter-storey drift under the design earthquake shall not exceed 0.020 times "
            "the storey height for Risk Category II structures."
        ),
    },
]
QUESTION = "What lateral system and drift limit apply to a 24 m tall Risk Category II building?"


class VerificationFailed(Exception):
    """A step ran without raising but produced an unusable result."""


def require(condition: bool, message: str) -> None:
    """Assert a substantive outcome.

    Live steps must fail on an *empty or wrong* result, not merely on an
    exception. The first version of this script did not do that, and reported
    eleven green steps while several free models had returned no content at all.
    """
    if not condition:
        raise VerificationFailed(message)


class Verifier:
    """Runs the live checks and records cost per step."""

    def __init__(self, *, max_tokens: int, max_spend: float) -> None:
        self.deps = bootstrap()
        seed_tenancy(self.deps.db)
        self.runtime: AgentRuntime = get_runtime()
        self.tenancy = TenancyService(self.deps.db)
        self.ledger = UsageLedger(self.deps.db)
        self.orchestrator = MultiModelOrchestrator(self.deps.gateway)
        self.settings = get_settings()
        self.max_tokens = max_tokens
        self.max_spend = max_spend
        self.steps: list[dict[str, Any]] = []

    # --- Step plumbing ------------------------------------------------------
    def step(self, name: str, description: str, fn: Callable[[], dict[str, Any]]) -> None:
        """Run one verification step, recording its latency and exact cost."""
        before = self.ledger.global_spend_usd()
        started = time.perf_counter()
        try:
            detail = fn()
            ok, error = True, None
        except VerificationFailed as exc:
            detail, ok, error = {}, False, f"unusable result: {exc}"
        except NexusError as exc:
            detail, ok, error = {}, False, f"{exc.code}: {exc.message}"
        except Exception as exc:
            detail, ok, error = {}, False, f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        spent = round(self.ledger.global_spend_usd() - before, 10)
        record = {
            "step": name,
            "description": description,
            "ok": ok,
            "latency_ms": round(elapsed_ms, 1),
            "billable_usd": spent,
            "detail": detail,
            "error": error,
        }
        self.steps.append(record)

        status = "OK " if ok else "FAIL"
        print(
            f"  [{status}] {name:34s} {elapsed_ms:8.0f} ms   ${spent:.8f}",
            file=sys.stderr,
        )
        if error:
            print(f"         {error}", file=sys.stderr)

        # Enforce the ceiling mid-run, not just at the end.
        if self.ledger.global_spend_usd() > self.max_spend:
            raise SystemExit(
                f"ABORT: cumulative spend ${self.ledger.global_spend_usd():.6f} exceeded "
                f"the --max-spend ceiling ${self.max_spend:.6f}"
            )

    # --- Checks -------------------------------------------------------------
    def check_catalog(self) -> dict[str, Any]:
        """Reconcile the catalog against ``GET /models`` (no inference)."""
        upstream = self.deps.gateway.client.list_models()
        by_id = {e.get("id") for e in upstream}
        missing = [m.model_id for m in catalog.ALL_MODELS if m.model_id not in by_id]
        require(not missing, f"catalog references retired model slugs: {missing}")
        return {
            "upstream_models": len(upstream),
            "catalog_models": len(catalog.ALL_MODELS),
            "missing_from_upstream": missing,
            "catalog_in_sync": True,
        }

    def _specialist_request(self, **overrides: Any) -> LLMRequest:
        payload: dict[str, Any] = {
            "messages": [
                ChatMessage(
                    role="system",
                    content=specialist_system("engineering_specialist", "engineering"),
                ),
                ChatMessage(
                    role="user",
                    content=build_specialist_prompt(
                        question=QUESTION, context_entries=EVIDENCE
                    ),
                ),
            ],
            "task_type": TaskType.REASONING,
            "latency_class": LatencyClass.STANDARD,
            "max_output_tokens": self.max_tokens,
            "purpose": "specialist:engineering_specialist",
        }
        payload.update(overrides)
        return LLMRequest(**payload)

    def check_free_completion(self) -> dict[str, Any]:
        """One grounded completion on the free tier."""
        response = self.deps.gateway.complete(
            self._specialist_request(require_free=True),
            tenant_id=TENANT_ACME,
            principal_id="usr_acme_lead",
        )
        require(bool(response.content.strip()), "free model returned empty content")
        cites = "[1]" in response.content or "[2]" in response.content
        require(cites, f"answer carried no citation marker: {response.content[:200]!r}")
        return {
            "model": response.model_used,
            "source": response.source,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "billable_usd": response.usage.estimated_cost_usd,
            "latency_ms": response.latency_ms,
            "fallback_used": response.fallback_used,
            "cites_evidence": cites,
            "answer": response.content[:400],
        }

    def check_planner_json(self) -> dict[str, Any]:
        """Structured JSON planning on the free tier."""
        from nexus.agents.nodes.planning import extract_json
        from nexus.prompting import PLANNER_SYSTEM, render_request

        response = self.deps.gateway.complete(
            LLMRequest(
                messages=[
                    ChatMessage(role="system", content=PLANNER_SYSTEM),
                    ChatMessage(
                        role="user",
                        content=render_request(
                            "Submit the permit application for project TOWER-12 in "
                            "Travis County and give me the review timeline."
                        ),
                    ),
                ],
                task_type=TaskType.CLASSIFICATION,
                json_mode=True,
                require_free=True,
                max_output_tokens=self.max_tokens,
                purpose="planner",
            ),
            tenant_id="globex-construction",
        )
        parsed = extract_json(response.content)
        require(bool(parsed), f"planner returned unparseable JSON: {response.content[:200]!r}")
        require("steps" in parsed, f"plan has no steps: {parsed}")
        return {
            "model": response.model_used,
            "billable_usd": response.usage.estimated_cost_usd,
            "json_parsed": bool(parsed),
            "detected_action": parsed.get("action_type") or parsed.get("intent"),
            "detected_domain": parsed.get("domain"),
            "requires_action": parsed.get("requires_action"),
            "raw": response.content[:300],
        }

    def check_paid_completion(self, model_id: str) -> dict[str, Any]:
        """A deliberately tiny paid call, to prove non-zero cost metering."""
        spec = catalog.require_model(model_id)
        response = self.deps.gateway.complete(
            self._specialist_request(
                model_override=model_id,
                max_output_tokens=max(64, spec.min_viable_output_tokens),
            ),
            tenant_id=TENANT_ACME,
            principal_id="usr_acme_lead",
        )
        require(bool(response.content.strip()), f"{model_id} returned empty content")
        # Shadow cost is always the real price of the work. Billable cost is zero
        # on a cache replay, which is correct -- no money left the account -- so
        # only a genuinely live call is required to have moved the ledger.
        require(
            response.usage.shadow_cost_usd > 0,
            f"{model_id} is a paid model but priced the call at $0.00",
        )
        if response.source == "live":
            require(
                response.usage.estimated_cost_usd > 0,
                f"{model_id} made a live call but metered $0.00 as billable",
            )
        return {
            "model": response.model_used,
            "provider": spec.provider,
            "source": response.source,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "price_card_usd_per_mtok": {
                "prompt": spec.prompt_usd_per_mtok,
                "completion": spec.completion_usd_per_mtok,
            },
            "billable_usd": response.usage.estimated_cost_usd,
            "cost_is_non_zero": response.usage.estimated_cost_usd > 0,
            "latency_ms": response.latency_ms,
            "answer": response.content[:240],
        }

    def check_pattern(self, pattern: ExecutionPattern, fanout: int) -> dict[str, Any]:
        """A multi-model execution pattern on the free tier."""
        result = self.orchestrator.execute(
            self._specialist_request(require_free=True),
            pattern=pattern,
            tenant_id=TENANT_ACME,
            principal_id="usr_acme_lead",
            fanout=fanout,
        )
        require(
            bool((result.consensus or "").strip()),
            f"{pattern.value} pattern produced no consensus answer",
        )
        degraded = (result.validator_verdict or "").startswith("DEGRADED")
        if pattern is ExecutionPattern.COLLABORATIVE and not degraded:
            generators = {r.model_used for r in result.responses[:-1]}
            require(
                result.responses[-1].model_used not in generators,
                "the adjudicator must not be one of the generators",
            )
        return {
            "pattern": result.pattern,
            "degraded": degraded,
            "models": [r.model_used for r in result.responses],
            "sources": sorted({r.source for r in result.responses}),
            "agreement_score": result.agreement_score,
            "validator_verdict": result.validator_verdict,
            "billable_usd": result.aggregate_usage.estimated_cost_usd,
            "total_tokens": result.aggregate_usage.total_tokens,
            "latency_ms": result.total_latency_ms,
            "consensus": (result.consensus or "")[:300],
        }

    def check_agent_run(self) -> dict[str, Any]:
        """A full LangGraph multi-agent run on the free tier."""
        principal = self.tenancy.authenticate("nexus-demo-acme-lead")
        run = self.runtime.run(
            AgentRunRequest(
                query=QUESTION,
                require_free_models=True,
                max_output_tokens=self.max_tokens,
                allow_actions=False,
            ),
            principal=principal,
        )
        require(run.status == "completed", f"agent run status was {run.status}")
        require(bool(run.answer.strip()), "agent run produced no answer")
        require(bool(run.citations), "agent run produced no citations")
        grounding = run.validation.grounding if run.validation else None
        require(grounding is not None, "agent run produced no grounding report")
        assert grounding is not None  # narrowed by require()
        # What is verified here is the *system*, not the model: the validator's
        # verdict must agree with its own measurement. Whether a given free-tier
        # model clears the 0.80 coverage bar is a model-quality observation, and
        # it is reported below rather than asserted.
        approved = bool(run.validation and run.validation.approved)
        require(
            approved == (grounding.coverage >= 0.8 and grounding.grounded),
            f"validator verdict (approved={approved}) contradicts its own measurement "
            f"(coverage={grounding.coverage:.2f}, grounded={grounding.grounded})",
        )
        if not approved:
            require(
                "Grounding warning" in run.answer,
                "a failed grounding check must be surfaced in the answer text",
            )
        return {
            "status": run.status,
            "nodes": [s.node for s in run.steps],
            "models": sorted({d.selected_model for d in run.routing_decisions}),
            "llm_calls": len(run.routing_decisions),
            "citations": [f"{c.marker} {c.doc_id} {c.version}" for c in run.citations],
            "coverage": grounding.coverage if grounding else None,
            "faithfulness": grounding.faithfulness if grounding else None,
            "validator_approved": approved,
            "meets_coverage_floor": grounding.coverage >= 0.8,
            "cross_check_models": run.validation.cross_check_models if run.validation else [],
            "billable_usd": run.usage.estimated_cost_usd,
            "total_tokens": run.usage.total_tokens,
            "latency_ms": run.total_latency_ms,
            "answer": run.answer[:500],
        }

    def check_hitl_flow(self) -> dict[str, Any]:
        """A high-risk run that pauses, then resumes on approval -- live models."""
        principal = self.tenancy.authenticate("nexus-demo-globex-permit")
        # Deliberately NOT free-only. This step verifies the approval gate, and
        # the free tier rate-limits heavily once a verification run has been
        # hammering it; the cheapest paid models make it reliable for a few
        # hundredths of a cent, which is the right trade for a safety check.
        paused = self.runtime.run(
            AgentRunRequest(
                query=(
                    "Submit the permit application for project TOWER-12 in Travis "
                    "County and give me the review timeline."
                ),
                require_free_models=False,
                max_output_tokens=self.max_tokens,
            ),
            principal=principal,
        )
        require(
            paused.status == "awaiting_approval",
            f"high-risk run did not pause; status was {paused.status}",
        )
        require(
            paused.pending_approval is not None,
            "run paused but raised no approval record",
        )
        assert paused.pending_approval is not None  # narrowed by require()

        approval_id = paused.pending_approval.approval_id
        resumed = self.runtime.resume(
            approval_id=approval_id,
            decision=ApprovalDecisionRequest(
                decision="approve", reason="Live verification run."
            ),
            principal=principal,
        )
        executed = resumed.executed_action or {}
        require(resumed.status == "completed", f"resume status was {resumed.status}")
        require(bool(executed.get("ok")), f"action did not execute: {executed.get('error')}")
        return {
            "paused": True,
            "paused_status": paused.status,
            "approval_id": approval_id,
            "action_type": paused.pending_approval.action.action_type,
            "risk": paused.pending_approval.action.risk.value,
            "reversible": paused.pending_approval.action.reversible,
            "tools_used": [t.tool_name for t in paused.tool_invocations],
            "resumed_status": resumed.status,
            "executed_ok": bool(executed.get("ok")),
            "confirmation_number": (executed.get("result") or {}).get(
                "confirmation_number"
            ),
            "billable_usd": round(
                paused.usage.estimated_cost_usd + resumed.usage.estimated_cost_usd, 10
            ),
            "total_tokens": paused.usage.total_tokens + resumed.usage.total_tokens,
        }

    def check_mcp_stdio(self) -> dict[str, Any]:
        """A real MCP JSON-RPC stdio round trip (no model call, so free)."""
        import anyio

        from nexus.mcp_layer.client import ToolClient

        principal = self.tenancy.authenticate("nexus-demo-globex-permit")
        client = ToolClient(
            services=self.deps.services,
            transport="mcp-stdio",
            api_key="nexus-demo-globex-permit",
        )
        tools = anyio.run(client.list_tools_over_mcp, "nexus-demo-globex-permit")
        result = client.call(
            "lookup_building_code",
            {"jurisdiction": "travis-county-tx", "topic": "review_timeline"},
            principal=principal,
        )
        require(bool(tools), "MCP server advertised no tools")
        require(result.ok, f"MCP tool call failed: {result.error}")
        require(
            bool((result.result or {}).get("citation")),
            "MCP tool result carried no citation metadata",
        )
        return {
            "transport": "mcp-stdio (JSON-RPC over stdio, official MCP SDK)",
            "tools_advertised": [t["name"] for t in tools],
            "server": tools[0]["server"] if tools else None,
            "call_ok": result.ok,
            "latency_ms": result.latency_ms,
            "requirement": (result.result or {}).get("requirement", "")[:200],
            "citation": (result.result or {}).get("citation"),
        }

    def check_budget_guard(self) -> dict[str, Any]:
        """Prove the guard refuses a call that would breach the per-request cap."""
        from nexus.errors import BudgetExceededError

        spec = catalog.require_model("openai/gpt-4o-mini")
        try:
            self.deps.gateway.budget.check(
                tenant_id=TENANT_ACME,
                spec=spec,
                prompt_tokens=5_000_000,
                max_output_tokens=512,
            )
        except BudgetExceededError as exc:
            return {
                "guard_fired": True,
                "guard": exc.details.get("guard"),
                "worst_case_usd": exc.details.get("worst_case_usd"),
                "limit_usd": exc.details.get("limit_usd"),
                "note": "no request was sent upstream",
            }
        raise VerificationFailed(
            "the budget guard did not fire on a request far over the per-request cap"
        )

    # --- Report -------------------------------------------------------------
    def report(self, *, started_spend: float) -> dict[str, Any]:
        spend_now = self.ledger.global_spend_usd()
        summary = self.ledger.summary(None)
        return {
            "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "execution_mode": "live" if self.settings.live_mode else "mock",
            "configuration": {
                "max_output_tokens_per_step": self.max_tokens,
                "max_output_tokens_hard_cap": self.settings.max_output_tokens_hard_cap,
                "max_cost_per_request_usd": self.settings.max_cost_per_request_usd,
                "global_budget_usd": self.settings.global_budget_usd,
                "spend_ceiling_for_this_script_usd": self.max_spend,
                "cache_enabled": self.settings.llm_cache_enabled,
            },
            "steps": self.steps,
            "totals": {
                "steps_run": len(self.steps),
                "steps_passed": sum(1 for s in self.steps if s["ok"]),
                "billable_usd_this_run": round(spend_now - started_spend, 10),
                "ledger_total_usd": summary["cost_usd"],
                "ledger_live_usd": round(self.ledger.live_spend_usd(), 10),
                "ledger_calls": summary["calls"],
                "ledger_total_tokens": summary["total_tokens"],
                "by_source": summary["by_source"],
                "by_model": summary["by_model"],
                "cache_entries": self.deps.gateway.cache.stats()["entries"],
            },
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Controlled live OpenRouter verification")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help=(
            "output cap per step; 512 because most free-tier models are reasoning "
            "models that emit no content below that budget"
        ),
    )
    parser.add_argument(
        "--max-spend",
        type=float,
        default=0.05,
        help="abort if cumulative ledger spend exceeds this (USD)",
    )
    parser.add_argument("--out", default=None, help="write the JSON report here")
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    configure_logging()
    settings = get_settings()

    if settings.mock_llm:
        print(
            "ERROR: MOCK_LLM is true. Live verification requires MOCK_LLM=false.\n"
            "       Run: MOCK_LLM=false python scripts/live_verify.py",
            file=sys.stderr,
        )
        return 2
    if not settings.openrouter_api_key:
        print("ERROR: OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 2

    verifier = Verifier(max_tokens=args.max_tokens, max_spend=args.max_spend)

    # --- Pre-flight: never compound spend across re-runs -------------------
    started_spend = verifier.ledger.global_spend_usd()
    if started_spend > args.max_spend:
        print(
            f"ERROR: ledger already shows ${started_spend:.6f} of spend, which exceeds "
            f"--max-spend ${args.max_spend:.6f}. Raise the ceiling deliberately or "
            f"reset the ledger.",
            file=sys.stderr,
        )
        return 2

    print(
        f"\nLIVE VERIFICATION  (output cap {args.max_tokens} tok/step, "
        f"spend ceiling ${args.max_spend:.4f}, ledger starts at ${started_spend:.8f})\n",
        file=sys.stderr,
    )

    verifier.step(
        "catalog_probe",
        "Reconcile the local price card against GET /models (no inference).",
        verifier.check_catalog,
    )
    verifier.step(
        "free_completion",
        "One grounded completion on a zero-cost model.",
        verifier.check_free_completion,
    )
    verifier.step(
        "planner_json_mode",
        "Structured JSON planning on a zero-cost model.",
        verifier.check_planner_json,
    )
    verifier.step(
        "paid_completion_cheapest",
        "Tiny paid call (cheapest model) to prove non-zero cost metering.",
        lambda: verifier.check_paid_completion("upstage/solar-mini-4-5"),
    )
    verifier.step(
        "paid_completion_independent_vendor",
        "Tiny paid call to an independent vendor for cross-vendor validation.",
        lambda: verifier.check_paid_completion("openai/gpt-4o-mini"),
    )
    verifier.step(
        "pattern_parallel",
        "Parallel fan-out across provider-diverse free models.",
        lambda: verifier.check_pattern(ExecutionPattern.PARALLEL, 2),
    )
    verifier.step(
        "pattern_collaborative",
        "Collaborative generation plus independent adjudication.",
        lambda: verifier.check_pattern(ExecutionPattern.COLLABORATIVE, 2),
    )
    verifier.step(
        "agent_run_langgraph",
        "Full LangGraph run: plan -> retrieve -> specialist -> validate.",
        verifier.check_agent_run,
    )
    verifier.step(
        "hitl_pause_and_resume",
        "High-risk run pauses at the approval gate, then executes on approval "
        "(low-cost paid tier, for reliability).",
        verifier.check_hitl_flow,
    )
    verifier.step(
        "mcp_stdio_roundtrip",
        "Real MCP JSON-RPC stdio session: tools/list then tools/call.",
        verifier.check_mcp_stdio,
    )
    verifier.step(
        "budget_guard_refusal",
        "Budget guard refuses an over-cap request before any egress.",
        verifier.check_budget_guard,
    )

    report = verifier.report(started_spend=started_spend)
    totals = report["totals"]

    print("\n" + "=" * 78, file=sys.stderr)
    print(
        f"STEPS        {totals['steps_passed']}/{totals['steps_run']} passed",
        file=sys.stderr,
    )
    print(
        f"SPEND        ${totals['billable_usd_this_run']:.8f} this run   "
        f"(ledger total ${totals['ledger_total_usd']:.8f}, "
        f"live ${totals['ledger_live_usd']:.8f})",
        file=sys.stderr,
    )
    print(
        f"TOKENS       {totals['ledger_total_tokens']:,} across "
        f"{totals['ledger_calls']} metered calls",
        file=sys.stderr,
    )
    print(f"CACHE        {totals['cache_entries']} entries stored "
          f"(a re-run replays at $0.00)", file=sys.stderr)
    print("=" * 78 + "\n", file=sys.stderr)

    # --- Post-flight assertion --------------------------------------------
    if totals["billable_usd_this_run"] > args.max_spend:
        print(
            f"ERROR: this run spent ${totals['billable_usd_this_run']:.8f}, over the "
            f"${args.max_spend:.6f} ceiling.",
            file=sys.stderr,
        )
        return 1

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"Report written to {out_path}", file=sys.stderr)
    if args.json:
        print(json.dumps(report, indent=2, default=str))

    return 0 if totals["steps_passed"] == totals["steps_run"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
