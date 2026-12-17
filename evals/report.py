"""Markdown rendering for evaluation reports.

Produces a report that can be pasted straight into a portfolio or a client
status update: headline metrics first, per-suite breakdown next, failures in
full, and the cost ledger last so the economics are impossible to miss.
"""

from __future__ import annotations

from typing import Any


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def _ms(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):,.0f} ms"


def _usd(value: Any) -> str:
    if value is None:
        return "n/a"
    amount = float(value)
    if amount == 0:
        return "$0.00"
    if amount < 0.0001:
        return f"${amount:.8f}"
    return f"${amount:.6f}"


SUITE_LABELS = {
    "routing": "Model routing",
    "rag": "Agentic RAG + citation grounding",
    "tool": "MCP tool selection & correctness",
    "hitl": "Human-in-the-loop approval flow",
    "acl": "Permission & tenant isolation",
}


def render_markdown(report: dict[str, Any]) -> str:
    """Render a full evaluation report as Markdown."""
    summary = report["summary"]
    quality = report["quality_metrics"]
    latency = report["latency"]
    cost = report["cost"]

    lines: list[str] = [
        "# NEXUS evaluation report",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Execution mode:** `{report['execution_mode']}`"
        + (
            "  (deterministic offline provider; billable spend is $0.00 by construction)"
            if report["execution_mode"] == "mock"
            else "  (live OpenRouter calls, subject to the budget guards)"
        ),
        "",
        "## Headline results",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Cases | **{summary['cases_passed']} / {summary['cases_total']} passed** "
        f"({_pct(summary['pass_rate'])}) |",
        f"| Individual assertions | {summary['assertions_passed']} / "
        f"{summary['assertions_total']} ({_pct(summary['assertion_pass_rate'])}) |",
        f"| Routing accuracy | {_pct(quality['routing_accuracy'])} |",
        f"| RAG case pass rate | {_pct(quality['rag_pass_rate'])} |",
        f"| Mean citation coverage | {_pct(quality['mean_citation_coverage'])} |",
        f"| Mean citation faithfulness | {_pct(quality['mean_citation_faithfulness'])} |",
        f"| Mean document recall | {_pct(quality['mean_document_recall'])} |",
        f"| Tool accuracy | {_pct(quality['tool_accuracy'])} |",
        f"| HITL correctness | {_pct(quality['hitl_correctness'])} |",
        f"| ACL isolation | {_pct(quality['acl_isolation'])} |",
        f"| ACL leak checks | {quality['acl_leak_checks']} run, "
        f"**{quality['acl_leaks_detected']} leaks** |",
        f"| Mean case latency | {_ms(latency['mean_ms'])} |",
        f"| p95 case latency | {_ms(latency['p95_ms'])} |",
        f"| Billable spend, this run | **{_usd(cost['billable_usd_this_run'])}** |",
        f"| Shadow cost (what live would have cost) | {_usd(cost['shadow_usd_this_run'])} |",
        f"| Tokens, this run | {cost['tokens_this_run']:,} |",
        f"| Wall clock | {summary['wall_clock_s']:.1f} s |",
        "",
        "## Results by suite",
        "",
        "| Suite | Cases | Pass rate | Mean latency | p95 latency |",
        "| --- | --- | --- | --- | --- |",
    ]

    for suite, bucket in sorted(report["by_type"].items()):
        label = SUITE_LABELS.get(suite, suite)
        lines.append(
            f"| {label} | {bucket['passed']}/{bucket['total']} | "
            f"{_pct(bucket['pass_rate'])} | {_ms(bucket['avg_latency_ms'])} | "
            f"{_ms(bucket['p95_latency_ms'])} |"
        )

    # --- Failures ----------------------------------------------------------
    failures = [r for r in report["results"] if not r["passed"]]
    lines += ["", "## Failures", ""]
    if not failures:
        lines.append("None. Every case passed.")
    else:
        for result in failures:
            lines += [
                f"### `{result['case_id']}` — {result['description']}",
                "",
                f"- **Type:** {result['type']}",
            ]
            if result.get("error"):
                lines.append(f"- **Error:** `{result['error']}`")
            for failure in result["failures"]:
                lines.append(f"- ❌ {failure}")
            lines.append("")

    # --- Case detail -------------------------------------------------------
    lines += [
        "",
        "## Case detail",
        "",
        "| Case | Type | Result | Assertions | Latency | Cost |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in report["results"]:
        passed_checks = sum(1 for c in result["checks"] if c["passed"])
        lines.append(
            f"| `{result['case_id']}` | {result['type']} | "
            f"{'✅ pass' if result['passed'] else '❌ fail'} | "
            f"{passed_checks}/{len(result['checks'])} | "
            f"{_ms(result['latency_ms'])} | {_usd(result['cost_usd'])} |"
        )

    # --- Grounding detail --------------------------------------------------
    grounded = [
        r
        for r in report["results"]
        if r["metrics"].get("coverage") is not None
    ]
    if grounded:
        lines += [
            "",
            "## Citation grounding detail",
            "",
            "| Case | Cited documents | Citations | Coverage | Faithfulness | Recall | Validator |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for result in grounded:
            metrics = result["metrics"]
            docs = ", ".join(metrics.get("cited_documents") or []) or "—"
            lines.append(
                f"| `{result['case_id']}` | {docs} | {metrics.get('citation_count', 0)} | "
                f"{_pct(metrics.get('coverage'))} | {_pct(metrics.get('faithfulness'))} | "
                f"{_pct(metrics.get('document_recall'))} | "
                f"{'approved' if metrics.get('validator_approved') else 'not approved'} |"
            )

    # --- Routing detail ----------------------------------------------------
    routing = [r for r in report["results"] if r["type"] == "routing"]
    if routing:
        lines += [
            "",
            "## Routing decisions",
            "",
            "| Case | Selected model | Free | Quality | Latency class | Candidates | Rejected | Worst-case cost |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for result in routing:
            metrics = result["metrics"]
            lines.append(
                f"| `{result['case_id']}` | `{metrics.get('selected_model')}` | "
                f"{'yes' if metrics.get('is_free') else 'no'} | {metrics.get('quality')} | "
                f"{metrics.get('latency_class')} | {metrics.get('candidates')} | "
                f"{metrics.get('rejected')} | {_usd(metrics.get('worst_case_cost_usd'))} |"
            )

    # --- HITL detail -------------------------------------------------------
    hitl = [r for r in report["results"] if r["type"] == "hitl"]
    if hitl:
        lines += [
            "",
            "## Human-in-the-loop flow",
            "",
            "| Case | Initial status | Action | Risk | Reversible | Decision | Final status | Executed |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for result in hitl:
            m = result["metrics"]
            lines.append(
                f"| `{result['case_id']}` | {m.get('initial_status')} | "
                f"{m.get('action_type') or '—'} | {m.get('risk')} | "
                f"{m.get('reversible')} | {m.get('decision')} | "
                f"{m.get('final_status') or '—'} | {m.get('executed')} |"
            )

    # --- Cost ledger -------------------------------------------------------
    lines += [
        "",
        "## Cost ledger",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Billable spend, this run | **{_usd(cost['billable_usd_this_run'])}** |",
        f"| Shadow cost, this run | {_usd(cost['shadow_usd_this_run'])} |",
        f"| Tokens, this run | {cost['tokens_this_run']:,} |",
        f"| Ledger total (all time, this installation) | {_usd(cost['ledger_total_usd'])} |",
        f"| Ledger live-call spend (all time) | {_usd(cost['ledger_live_usd'])} |",
        f"| Ledger recorded calls | {cost['ledger_calls']:,} |",
        f"| Global hard cap | {_usd(cost['global_budget_usd'])} |",
        "",
    ]
    if report["execution_mode"] == "mock":
        lines.append(
            "> Billable spend is $0.00 because the run used the deterministic offline "
            "provider. The shadow-cost column is what the same workload would have cost "
            "against live catalog pricing, so the economics stay visible without "
            "spending anything."
        )
    return "\n".join(lines) + "\n"
