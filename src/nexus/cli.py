"""``nexus`` command-line interface.

A complete demo path that needs no HTTP server::

    nexus seed                       # install demo tenants + API keys
    nexus ingest                     # index the sample corpus
    nexus status                     # mode, budget, catalog, index, tools
    nexus search "drift limit"       # ACL-filtered hybrid retrieval
    nexus tools                      # list MCP tools
    nexus call lookup_building_code --args '{...}'
    nexus run "..."                  # full multi-agent workflow
    nexus approvals                  # pending human approvals
    nexus decide <id> approve        # resume the interrupted thread
    nexus usage                      # token/cost ledger
    nexus serve                      # start the API + demo UI

Output is human-readable by default; ``--json`` prints machine-readable JSON for
every command, which is what the verification scripts consume.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from nexus import __version__
from nexus.config import get_settings
from nexus.observability import configure_logging

# Printing goes to stdout; logs go to stderr, so `--json` output stays clean.
_JSON = False


def emit(payload: dict[str, Any], human: str = "") -> None:
    """Print JSON or a human-readable rendering."""
    if _JSON:
        print(json.dumps(payload, indent=2, default=str))
    elif human:
        print(human)
    else:
        print(json.dumps(payload, indent=2, default=str))


def _principal(api_key: str):
    from nexus.persistence.db import get_database
    from nexus.tenancy.service import TenancyService

    return TenancyService(get_database()).authenticate(api_key)


def _runtime():
    from nexus.api.deps import get_runtime

    return get_runtime()


# --- Commands ---------------------------------------------------------------


def cmd_seed(args: argparse.Namespace) -> int:
    from nexus.persistence.db import get_database
    from nexus.tenancy import seed_tenancy

    db = get_database()
    if args.reset:
        db.wipe()
    counts = seed_tenancy(db)
    from nexus.tenancy.seed import DEMO_API_KEYS

    emit(
        {"seeded": counts, "api_keys": list(DEMO_API_KEYS)},
        human=(
            f"Seeded {counts['tenants']} tenants and {counts['api_keys']} API keys.\n"
            + "\n".join(
                f"  {k:32s} {v['tenant_id']:22s} {v['role']}"
                for k, v in DEMO_API_KEYS.items()
            )
        ),
    )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from nexus.rag.retriever import HybridRetriever

    settings = get_settings()
    retriever = HybridRetriever(settings=settings)
    stats = retriever.ingest_directory(args.path or settings.resolve_path("data/sample_docs"))
    emit(
        stats,
        human=(
            f"Indexed {stats['documents']} documents into {stats['chunks']} chunks.\n"
            f"  by tenant:         {stats['by_tenant']}\n"
            f"  by domain:         {stats['by_domain']}\n"
            f"  by classification: {stats['by_classification']}"
        ),
    )
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    from nexus.api.deps import bootstrap

    deps = bootstrap()
    settings = deps.settings
    gateway = deps.gateway.status()
    payload = {
        "version": __version__,
        "mode": gateway["mode"],
        "budget": gateway["budget"],
        "cache": gateway["cache"],
        "catalog_size": gateway["catalog_size"],
        "free_models": gateway["free_models"],
        "retrieval": deps.retriever.stats(),
        "tools": deps.tools.tool_names(),
        "hitl_threshold": settings.hitl_risk_threshold,
        "token_hard_cap": settings.max_output_tokens_hard_cap,
    }
    b = gateway["budget"]
    dense = payload["retrieval"]["dense"]
    emit(
        payload,
        human=(
            f"NEXUS v{__version__}\n"
            f"  execution mode     {gateway['mode']}"
            f"{'  (deterministic, $0.00)' if gateway['mode'] == 'mock' else '  (billable)'}\n"
            f"  global budget      {b['global_spent_usd']:.8f} / {b['global_budget_usd']:.2f} USD "
            f"(live spend {b['live_spent_usd']:.8f})\n"
            f"  per-request cap    {b['max_cost_per_request_usd']} USD\n"
            f"  output token cap   {settings.max_output_tokens_hard_cap}\n"
            f"  model catalog      {gateway['catalog_size']} models "
            f"({len(gateway['free_models'])} free)\n"
            f"  cache              {gateway['cache']['entries']} entries\n"
            f"  retrieval index    {dense['documents']} docs / {dense['chunks']} chunks "
            f"({dense['embedder']}, dim {dense['dim']})\n"
            f"  mcp tools          {', '.join(deps.tools.tool_names())}\n"
            f"  hitl threshold     {settings.hitl_risk_threshold}"
        ),
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from nexus.api.deps import bootstrap
    from nexus.rag.retriever import AccessContext

    principal = _principal(args.api_key)
    retriever = bootstrap().retriever
    result = retriever.retrieve(
        args.query,
        access=AccessContext.from_principal(principal),
        top_k=args.top_k,
        domain=args.domain,
    )
    payload = {
        "query": result.query,
        "role": principal.role,
        "tenant_id": principal.tenant_id,
        "visible_chunks": result.total_candidates,
        "acl_filtered_chunks": result.acl_filtered_count,
        "latency_ms": result.latency_ms,
        "hits": [
            {
                "doc_id": h.document.doc_id,
                "section": h.chunk.section,
                "version": h.document.version,
                "fused": h.fused_score,
                "dense": h.dense_score,
                "bm25": h.lexical_score,
                "retrievers": h.retrievers,
                "excerpt": h.chunk.text[:200],
            }
            for h in result.hits
        ],
    }
    lines = [
        f'Query: "{result.query}"',
        f"  as {principal.role} @ {principal.tenant_id} | "
        f"{result.total_candidates} chunks visible, "
        f"{result.acl_filtered_count} blocked by ACL | {result.latency_ms:.1f} ms",
        "",
    ]
    for i, hit in enumerate(result.hits, 1):
        lines.append(
            f"  [{i}] {hit.document.doc_id} {hit.document.version}  "
            f"fused={hit.fused_score:.4f} dense={hit.dense_score:.3f} "
            f"bm25={hit.lexical_score:.2f} via={'+'.join(hit.retrievers)}"
        )
        lines.append(f"      {hit.chunk.section}")
        lines.append(f"      {hit.chunk.text[:160]}...")
    emit(payload, human="\n".join(lines))
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    from nexus.api.deps import bootstrap

    principal = _principal(args.api_key)
    tools = bootstrap().tools
    descriptors = tools.list_tools(principal)
    payload = {"visible": len(descriptors), "total": len(tools.tool_names()), "tools": descriptors}
    lines = [f"{len(descriptors)} of {len(tools.tool_names())} tools invocable by {principal.role}:"]
    for d in descriptors:
        ann = d["annotations"]
        lines.append(
            f"  {d['name']:28s} risk={ann['riskTier']:8s} "
            f"{'read-only' if ann['readOnlyHint'] else 'MUTATING (needs approval)'}"
        )
        lines.append(f"      {d['description'][:110]}")
    emit(payload, human="\n".join(lines))
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    from nexus.api.deps import bootstrap

    principal = _principal(args.api_key)
    try:
        arguments = json.loads(args.args) if args.args else {}
    except json.JSONDecodeError as exc:
        print(f"--args is not valid JSON: {exc}", file=sys.stderr)
        return 2
    result = bootstrap().tools.call(
        args.tool,
        arguments,
        principal=principal,
        transport=args.transport,
        api_key=args.api_key,
    )
    payload = {
        "tool": result.tool_name,
        "transport": args.transport,
        "ok": result.ok,
        "latency_ms": result.latency_ms,
        "result": result.result,
        "error": result.error,
    }
    emit(
        payload,
        human=(
            f"{result.tool_name} via {args.transport}: "
            f"{'OK' if result.ok else 'ERROR'} in {result.latency_ms:.1f} ms\n"
            + json.dumps(result.result if result.ok else result.error, indent=2, default=str)
        ),
    )
    return 0 if result.ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    from nexus.schemas.agent import AgentRunRequest
    from nexus.schemas.common import ExecutionPattern, LatencyClass

    principal = _principal(args.api_key)
    request = AgentRunRequest(
        query=args.query,
        pattern=ExecutionPattern(args.pattern),
        latency_class=LatencyClass(args.latency),
        require_free_models=args.free,
        max_output_tokens=args.max_tokens,
        thread_id=args.thread,
        allow_actions=not args.no_actions,
    )
    response = _runtime().run(request, principal=principal)
    payload = response.model_dump(mode="json")

    lines = [
        f"status: {response.status}   risk: {response.risk}   "
        f"thread: {response.thread_id}",
        f"cost: ${response.usage.estimated_cost_usd:.8f} billable "
        f"(${response.usage.shadow_cost_usd:.8f} shadow) | "
        f"{response.usage.total_tokens} tokens | {response.total_latency_ms:.0f} ms",
        "",
        "ANSWER",
        response.answer or "(none)",
        "",
    ]
    if response.citations:
        lines.append("CITATIONS")
        lines.extend(
            f"  {c.marker} {c.doc_id} {c.version}  {c.section}" for c in response.citations
        )
        lines.append("")
    if response.validation:
        v = response.validation
        lines.append(
            f"VALIDATION approved={v.approved} "
            f"coverage={v.grounding.coverage:.0%} "
            f"faithfulness={v.grounding.faithfulness:.0%} "
            f"cross-check={', '.join(v.cross_check_models) or 'none'}"
        )
    if response.tool_invocations:
        lines.append("TOOLS " + ", ".join(
            f"{t.tool_name}{'' if t.ok else '(failed)'}" for t in response.tool_invocations
        ))
    if response.pending_approval:
        action = response.pending_approval.action
        lines += [
            "",
            "*** HUMAN APPROVAL REQUIRED ***",
            f"  approval_id: {response.pending_approval.approval_id}",
            f"  action:      {action.action_type} (risk {action.risk}, "
            f"{'reversible' if action.reversible else 'IRREVERSIBLE'})",
            f"  summary:     {action.summary}",
            f"  payload:     {json.dumps(action.payload)[:300]}",
            "",
            f"  nexus decide {response.pending_approval.approval_id} approve"
            f" --api-key {args.api_key}",
        ]
    if response.executed_action:
        lines += ["", "EXECUTED ACTION", json.dumps(response.executed_action, indent=2, default=str)]
    lines.append("")
    lines.append("NODE TIMELINE  " + " -> ".join(s.node for s in response.steps))
    emit(payload, human="\n".join(lines))
    return 0


def cmd_approvals(args: argparse.Namespace) -> int:
    principal = _principal(args.api_key)
    pending = _runtime().pending_approvals(principal)
    payload = {"count": len(pending), "pending": [p.model_dump(mode="json") for p in pending]}
    if not pending:
        emit(payload, human="No pending approvals.")
        return 0
    lines = [f"{len(pending)} pending approval(s) for {principal.tenant_id}:"]
    for record in pending:
        lines += [
            f"  {record.approval_id}  {record.action.action_type}  "
            f"risk={record.action.risk}  thread={record.thread_id}",
            f"      {record.action.summary[:140]}",
        ]
    emit(payload, human="\n".join(lines))
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    from nexus.schemas.approvals import ApprovalDecisionRequest

    principal = _principal(args.api_key)
    edited = None
    if args.payload:
        try:
            edited = json.loads(args.payload)
        except json.JSONDecodeError as exc:
            print(f"--payload is not valid JSON: {exc}", file=sys.stderr)
            return 2
    response = _runtime().resume(
        approval_id=args.approval_id,
        decision=ApprovalDecisionRequest(
            decision=args.decision, reason=args.reason, edited_payload=edited
        ),
        principal=principal,
    )
    payload = response.model_dump(mode="json")
    executed = response.executed_action or {}
    emit(
        payload,
        human=(
            f"decision: {args.decision}   run status: {response.status}\n"
            f"executed: {executed.get('ok', 'nothing executed')}"
            f"{'  via ' + str(executed.get('executor')) if executed.get('executor') else ''}\n"
            + (json.dumps(executed.get("result") or executed.get("error"), indent=2, default=str)
               if executed else "")
            + f"\n\nFINAL ANSWER\n{response.answer}"
        ),
    )
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    from nexus.persistence.db import get_database
    from nexus.persistence.repositories import UsageLedger

    ledger = UsageLedger(get_database())
    tenant = None
    if args.api_key:
        tenant = _principal(args.api_key).tenant_id
    summary = ledger.summary(tenant)
    summary["global_spend_usd"] = round(ledger.global_spend_usd(), 8)
    summary["live_spend_usd"] = round(ledger.live_spend_usd(), 8)
    lines = [
        f"Usage for {summary['tenant_id']}:",
        f"  calls           {summary['calls']}",
        f"  prompt tokens   {summary['prompt_tokens']}",
        f"  completion toks {summary['completion_tokens']}",
        f"  total tokens    {summary['total_tokens']}",
        f"  billable cost   ${summary['cost_usd']:.8f}",
        f"  avg latency     {summary['avg_latency_ms']:.1f} ms",
        f"  by source       {summary['by_source']}",
        "",
        f"  GLOBAL spend    ${summary['global_spend_usd']:.8f}  "
        f"(live only: ${summary['live_spend_usd']:.8f})",
    ]
    emit(summary, human="\n".join(lines))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    print(f"NEXUS API + demo UI -> http://{host}:{port}  (OpenAPI at /docs)", file=sys.stderr)
    uvicorn.run(
        "nexus.api.app:app",
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
        reload=args.reload,
    )
    return 0


def cmd_mcp_server(_args: argparse.Namespace) -> int:
    from nexus.mcp_layer.server import main as mcp_main

    return mcp_main()


# --- Parser -----------------------------------------------------------------

DEFAULT_KEY = "nexus-demo-acme-lead"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexus",
        description="NEXUS - Enterprise Multi-LLM Orchestration & Agent Runtime",
    )
    parser.add_argument("--version", action="version", version=f"nexus {__version__}")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_key(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument(
            "--api-key",
            default=DEFAULT_KEY,
            help=f"demo API key identifying the caller (default: {DEFAULT_KEY})",
        )
        return p

    p = sub.add_parser("seed", help="install demo tenants and API keys")
    p.add_argument("--reset", action="store_true", help="wipe all data first")
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("ingest", help="index the sample document corpus")
    p.add_argument("--path", default=None, help="corpus directory")
    p.set_defaults(func=cmd_ingest)

    sub.add_parser("status", help="show mode, budget, catalog, index and tools").set_defaults(
        func=cmd_status
    )

    p = with_key(sub.add_parser("search", help="ACL-filtered hybrid retrieval"))
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--domain", default=None)
    p.set_defaults(func=cmd_search)

    with_key(sub.add_parser("tools", help="list MCP tools")).set_defaults(func=cmd_tools)

    p = with_key(sub.add_parser("call", help="invoke an MCP tool"))
    p.add_argument("tool")
    p.add_argument("--args", default="{}", help="JSON arguments")
    p.add_argument(
        "--transport", choices=["in-process", "mcp-stdio"], default="in-process"
    )
    p.set_defaults(func=cmd_call)

    p = with_key(sub.add_parser("run", help="run the multi-agent workflow"))
    p.add_argument("query")
    p.add_argument(
        "--pattern",
        choices=["independent", "parallel", "sequential", "collaborative"],
        default="independent",
    )
    p.add_argument("--latency", choices=["realtime", "standard", "batch"], default="standard")
    p.add_argument("--free", action="store_true", help="restrict to zero-cost models")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--thread", default=None, help="continue an existing thread")
    p.add_argument("--no-actions", action="store_true", help="forbid side-effecting actions")
    p.set_defaults(func=cmd_run)

    with_key(sub.add_parser("approvals", help="list pending approvals")).set_defaults(
        func=cmd_approvals
    )

    p = with_key(sub.add_parser("decide", help="approve, reject or edit a pending action"))
    p.add_argument("approval_id")
    p.add_argument("decision", choices=["approve", "reject", "edit"])
    p.add_argument("--reason", default="")
    p.add_argument("--payload", default=None, help="JSON payload for an 'edit' decision")
    p.set_defaults(func=cmd_decide)

    p = sub.add_parser("usage", help="token and cost ledger")
    p.add_argument("--api-key", default=None, help="scope to one tenant")
    p.set_defaults(func=cmd_usage)

    p = sub.add_parser("serve", help="start the API and demo UI")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    sub.add_parser("mcp-server", help="run the MCP stdio server").set_defaults(
        func=cmd_mcp_server
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    global _JSON
    parser = build_parser()
    args = parser.parse_args(argv)
    _JSON = bool(getattr(args, "json", False))
    configure_logging()

    from nexus.errors import NexusError

    try:
        return int(args.func(args))
    except NexusError as exc:
        if _JSON:
            print(json.dumps(exc.to_dict(), indent=2))
        else:
            print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
            if exc.details:
                print(f"  {json.dumps(exc.details, default=str)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
