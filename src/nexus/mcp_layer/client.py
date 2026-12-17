"""MCP tool client with two interchangeable transports.

``in-process``
    Dispatches straight against the :class:`~nexus.mcp_layer.registry.ToolRegistry`.
    This is the default for agent runs and tests: no subprocess, no event-loop
    juggling, microsecond latency, and identical validation/authorisation
    because it is the same registry the server wraps.

``mcp-stdio``
    Spawns ``python -m nexus.mcp_layer.server`` and speaks real MCP JSON-RPC
    over stdio using the official SDK client. This is what proves the tool plane
    is genuinely MCP-compliant rather than MCP-shaped.

Both paths return the same :class:`~nexus.mcp_layer.registry.ToolResult`, so the
agent runtime is transport-agnostic and the eval suite can assert that the two
transports agree -- which is exactly the test that keeps them from drifting.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Literal

from nexus.config import PROJECT_ROOT
from nexus.mcp_layer.registry import (
    ToolContext,
    ToolRegistry,
    ToolResult,
    build_registry,
)
from nexus.observability import get_logger, span
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

Transport = Literal["in-process", "mcp-stdio"]


class ToolClient:
    """Uniform tool-invocation facade over both transports."""

    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        services: dict[str, Any] | None = None,
        transport: Transport = "in-process",
        api_key: str | None = None,
    ) -> None:
        """
        Args:
            registry: tool registry to dispatch against (default: the standard
                enterprise registry).
            services: handles injected into :class:`ToolContext` (e.g. the
                retriever for knowledge search).
            transport: default transport for :meth:`call`.
            api_key: raw API key forwarded to the MCP server subprocess so it can
                authenticate the session. Required only for ``mcp-stdio``; the
                in-process path authorises against the passed principal instead.
        """
        self.registry = registry or build_registry()
        self.services = services or {}
        self.transport: Transport = transport
        self.api_key = api_key

    # --- Discovery ----------------------------------------------------------
    def list_tools(self, principal: Principal | None = None) -> list[dict[str, Any]]:
        """Tool descriptors visible to ``principal``."""
        return self.registry.descriptors(principal)

    def tool_names(self) -> list[str]:
        return self.registry.names()

    def requires_approval(self, tool_name: str) -> bool:
        """Whether this tool must pass the HITL gate before execution."""
        from nexus.config import get_settings

        definition = self.registry.get(tool_name)
        return not definition.read_only and get_settings().requires_approval(
            definition.risk.value
        )

    # --- Invocation ---------------------------------------------------------
    def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        principal: Principal,
        transport: Transport | None = None,
        api_key: str | None = None,
    ) -> ToolResult:
        """Invoke a tool over the selected transport."""
        chosen = transport or self.transport
        if chosen == "mcp-stdio":
            return self.call_over_mcp(
                tool_name, arguments, principal=principal, api_key=api_key
            )
        with span("tool.in_process", tool=tool_name):
            return self.registry.call(
                tool_name,
                arguments,
                ToolContext(principal=principal, services=self.services),
            )

    def call_over_mcp(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        principal: Principal,
        api_key: str | None = None,
    ) -> ToolResult:
        """Invoke a tool through a real MCP stdio session.

        Spawns the server, performs the ``initialize`` handshake, calls the tool
        and tears the session down. Deliberately synchronous at the boundary so
        the LangGraph nodes (which are sync) can use it without an event loop of
        their own.

        The server authenticates the session from the forwarded API key, so the
        tool executes under the *same* principal the caller was authenticated as
        -- the subprocess never inherits ambient privilege.
        """
        import anyio

        key = api_key or self.api_key
        if not key:
            return ToolResult(
                tool_name=tool_name,
                ok=False,
                error=(
                    "MCP stdio transport requires an API key: construct ToolClient "
                    "with api_key=... or pass api_key= to call()"
                ),
            )

        started = time.perf_counter()
        with span("tool.mcp_stdio", tool=tool_name):
            try:
                payload = anyio.run(self._mcp_session_call, tool_name, arguments, key)
            except Exception as exc:
                latency = (time.perf_counter() - started) * 1000.0
                log.error("mcp.client_failed", tool=tool_name, error=str(exc)[:300])
                return ToolResult(
                    tool_name=tool_name,
                    ok=False,
                    error=f"MCP transport failure: {type(exc).__name__}: {exc}",
                    latency_ms=round(latency, 3),
                )

        latency = (time.perf_counter() - started) * 1000.0
        ok = bool(payload.get("ok")) and not payload.get("is_error")
        return ToolResult(
            tool_name=tool_name,
            ok=ok,
            result=payload.get("result") if ok else None,
            error=None if ok else str(payload.get("error") or payload),
            latency_ms=round(latency, 3),
        )

    async def _mcp_session_call(
        self, tool_name: str, arguments: dict[str, Any], api_key: str
    ) -> dict[str, Any]:
        """One full MCP stdio session: connect, initialize, call, close."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = dict(os.environ)
        env["NEXUS_API_KEY"] = api_key
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        env["PYTHONIOENCODING"] = "utf-8"
        # The child must not emit INFO logs onto its stderr pipe faster than we
        # drain it; WARNING keeps the handshake clean.
        env["LOG_LEVEL"] = "WARNING"

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "nexus.mcp_layer.server"],
            env=env,
            cwd=str(PROJECT_ROOT),
        )

        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return self._unwrap(result)

    @staticmethod
    def _unwrap(result: Any) -> dict[str, Any]:
        """Extract the JSON payload from an SDK ``CallToolResult``."""
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict):
            payload = dict(structured)
            payload.setdefault("is_error", bool(getattr(result, "is_error", False)))
            return payload

        for block in getattr(result, "content", []) or []:
            text = getattr(block, "text", None)
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                parsed.setdefault("is_error", bool(getattr(result, "is_error", False)))
                return parsed
        return {"ok": False, "error": "MCP response contained no JSON payload"}

    async def list_tools_over_mcp(self, api_key: str) -> list[dict[str, Any]]:
        """``tools/list`` over a real MCP session (used by the verification script)."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = dict(os.environ)
        env["NEXUS_API_KEY"] = api_key
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        env["PYTHONIOENCODING"] = "utf-8"
        env["LOG_LEVEL"] = "WARNING"
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "nexus.mcp_layer.server"],
            env=env,
            cwd=str(PROJECT_ROOT),
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            init = await session.initialize()
            listing = await session.list_tools()
            return [
                    {
                        "name": tool.name,
                        "title": tool.title,
                        "description": (tool.description or "")[:160],
                        "server": getattr(getattr(init, "server_info", None), "name", ""),
                        "meta": tool.meta or {},
                    }
                    for tool in listing.tools
                ]
