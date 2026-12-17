"""MCP tool endpoints: discovery and invocation over either transport.

The ``transport`` parameter on invocation is what makes the MCP claim
verifiable from outside the process: the same call can be dispatched
in-process or routed through a real ``stdio`` JSON-RPC session against
``python -m nexus.mcp_layer.server``, and both must return the same result.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from nexus.api.deps import CurrentPrincipal, ToolClientDep, require_scope
from nexus.observability import get_logger
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

router = APIRouter(prefix="/v1/tools", tags=["mcp-tools"])

InvokeScope = Annotated[Principal, Depends(require_scope("tools:invoke"))]


class ToolCallRequest(BaseModel):
    """Tool invocation request."""

    tool: str = Field(min_length=1, max_length=120)
    arguments: dict[str, Any] = Field(default_factory=dict)
    transport: Literal["in-process", "mcp-stdio"] = Field(
        default="in-process",
        description=(
            "'in-process' dispatches against the tool registry directly; "
            "'mcp-stdio' spawns the MCP server and speaks real JSON-RPC to it "
            "(slower: includes process start-up and corpus ingest)."
        ),
    )


@router.get("", summary="List tools the caller may invoke")
def list_tools(principal: CurrentPrincipal, tools: ToolClientDep) -> dict[str, Any]:
    """MCP ``tools/list`` filtered by the caller's scopes."""
    descriptors = tools.list_tools(principal)
    return {
        "server": "nexus-enterprise-tools",
        "transports": ["in-process", "mcp-stdio"],
        "visible_to_caller": len(descriptors),
        "total_registered": len(tools.tool_names()),
        "tools": descriptors,
    }


@router.get("/{tool_name}/schema", summary="JSON Schema for one tool")
def tool_schema(tool_name: str, tools: ToolClientDep) -> dict[str, Any]:
    """The validated input schema and risk annotations for a tool."""
    definition = tools.registry.get(tool_name)
    return {
        **definition.mcp_descriptor(),
        "requires_human_approval": tools.requires_approval(tool_name),
    }


@router.post("/call", summary="Invoke a tool")
def call_tool(
    payload: ToolCallRequest,
    principal: InvokeScope,
    tools: ToolClientDep,
    request: Request,
) -> dict[str, Any]:
    """Invoke a read-only tool directly.

    Tools that mutate state are refused here with a 409 and a pointer to the
    agent workflow: side effects must pass the human approval gate, and letting
    this endpoint bypass it would make the gate decorative.
    """
    definition = tools.registry.get(payload.tool)
    if not definition.read_only:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=409,
            detail=(
                f"Tool '{payload.tool}' mutates state (risk={definition.risk.value}) and "
                f"cannot be invoked directly. Run it through POST /v1/agents/run, "
                f"which routes it to the human-in-the-loop approval gate."
            ),
        )

    api_key = getattr(request.state, "api_key", None)
    result = tools.call(
        payload.tool,
        payload.arguments,
        principal=principal,
        transport=payload.transport,
        api_key=api_key,
    )
    return {
        "tool": result.tool_name,
        "transport": payload.transport,
        "ok": result.ok,
        "latency_ms": result.latency_ms,
        "result": result.result,
        "error": result.error,
    }
