"""MCP server exposing the enterprise tool plane over JSON-RPC stdio.

Built on the official Python MCP SDK (``mcp>=2``) low-level ``Server``, which
gives direct control over the ``tools/list`` and ``tools/call`` handlers -- the
right fit here because the tool definitions, their JSON Schemas and their
authorisation rules already live in :mod:`nexus.mcp_layer.registry`. The server
is a thin protocol adapter over that registry, so an MCP client and an
in-process caller get identical behaviour.

Authentication
--------------
The server is launched as a subprocess by a client that passes ``NEXUS_API_KEY``
in the child environment. The server resolves that key to a
:class:`~nexus.schemas.tenancy.Principal` on startup, and every tool call runs
under it. Two consequences:

* ``tools/list`` only advertises tools the principal is allowed to invoke;
* the knowledge-search tool is ACL-scoped to that principal's tenant, role and
  groups, so an MCP client cannot read another tenant's documents.

Run it standalone with::

    NEXUS_API_KEY=nexus-demo-acme-lead python -m nexus.mcp_layer.server
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from nexus import __version__
from nexus.errors import NexusError
from nexus.mcp_layer.registry import ToolContext, ToolRegistry, build_registry
from nexus.observability import configure_logging, get_logger
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

SERVER_NAME = "nexus-enterprise-tools"
SERVER_INSTRUCTIONS = (
    "Enterprise engineering tool plane for the NEXUS orchestration platform. "
    "Provides permission-scoped project knowledge search, building-code "
    "lookups, deterministic cost/schedule estimation, and a high-risk permit "
    "submission tool that requires human approval upstream. All results carry "
    "document ids, sections and versions so answers can be cited."
)


def _to_mcp_tool(descriptor: dict[str, Any]) -> types.Tool:
    """Convert a registry descriptor into an SDK ``Tool``."""
    annotations = descriptor.get("annotations") or {}
    return types.Tool(
        name=descriptor["name"],
        title=descriptor.get("title"),
        description=descriptor.get("description", ""),
        input_schema=descriptor["inputSchema"],
        annotations=types.ToolAnnotations(
            title=descriptor.get("title"),
            read_only_hint=bool(annotations.get("readOnlyHint", True)),
            destructive_hint=bool(annotations.get("destructiveHint", False)),
            idempotent_hint=bool(annotations.get("readOnlyHint", True)),
            open_world_hint=False,
        ),
        meta={
            "riskTier": annotations.get("riskTier", "low"),
            "requiredScopes": annotations.get("requiredScopes", []),
        },
    )


def resolve_principal() -> Principal:
    """Resolve the server's operating principal from ``NEXUS_API_KEY``."""
    from nexus.persistence.db import get_database
    from nexus.tenancy.seed import seed_tenancy
    from nexus.tenancy.service import TenancyService

    api_key = os.environ.get("NEXUS_API_KEY", "")
    db = get_database()
    # Idempotent: makes the server runnable standalone against a fresh database.
    seed_tenancy(db)
    return TenancyService(db).authenticate(api_key)


def build_services() -> dict[str, Any]:
    """Construct the service handles tool handlers depend on."""
    from nexus.config import get_settings
    from nexus.rag.retriever import HybridRetriever

    settings = get_settings()
    retriever = HybridRetriever(settings=settings)
    retriever.ingest_directory(settings.resolve_path("data/sample_docs").parent / "sample_docs")
    return {"retriever": retriever}


def create_server(
    *,
    principal: Principal,
    registry: ToolRegistry | None = None,
    services: dict[str, Any] | None = None,
) -> Server:
    """Build the MCP server bound to ``principal``."""
    registry = registry or build_registry()
    services = services or {}
    context = ToolContext(principal=principal, services=services)

    async def on_list_tools(
        _ctx: Any, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        descriptors = registry.descriptors(principal)
        log.info(
            "mcp.tools_list",
            tenant_id=principal.tenant_id,
            role=principal.role,
            advertised=len(descriptors),
            total=len(registry.names()),
        )
        return types.ListToolsResult(tools=[_to_mcp_tool(d) for d in descriptors])

    async def on_call_tool(
        _ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        name = params.name
        arguments = dict(params.arguments or {})
        try:
            result = registry.call(name, arguments, context)
        except NexusError as exc:
            # Authorisation / validation / unknown-tool failures are protocol
            # errors from the client's point of view: return is_error with a
            # machine-readable envelope rather than crashing the session.
            log.warning("mcp.tool_rejected", tool=name, code=exc.code, error=exc.message)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(exc.to_dict()))],
                structured_content=exc.to_dict(),
                is_error=True,
            )

        payload: dict[str, Any] = {
            "ok": result.ok,
            "tool": result.tool_name,
            "latency_ms": result.latency_ms,
        }
        if result.ok:
            payload["result"] = result.result
        else:
            payload["error"] = result.error

        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text", text=json.dumps(payload, indent=2, default=str)
                )
            ],
            structured_content=payload,
            is_error=not result.ok,
        )

    return Server(
        SERVER_NAME,
        version=__version__,
        title="NEXUS Enterprise Tools",
        instructions=SERVER_INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        get_tool_input_schema=lambda tool_name: (
            registry.get(tool_name).input_schema if tool_name in registry.names() else None
        ),
    )


async def serve_stdio() -> None:
    """Run the MCP server over stdio until the client disconnects."""
    # Logs must go to stderr: stdout is the JSON-RPC transport.
    configure_logging()
    principal = resolve_principal()
    server = create_server(principal=principal, services=build_services())
    log.info(
        "mcp.server_start",
        server=SERVER_NAME,
        version=__version__,
        tenant_id=principal.tenant_id,
        principal=principal.principal_id,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> int:
    """Console entrypoint."""
    import anyio

    try:
        anyio.run(serve_stdio)
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return 130
    except NexusError as exc:
        print(json.dumps(exc.to_dict()), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
