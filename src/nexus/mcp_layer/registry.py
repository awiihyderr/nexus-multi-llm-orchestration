"""Tool registry: schema validation, permission checks and dispatch.

This is the authoritative definition of the enterprise tool plane. The MCP
server (:mod:`nexus.mcp_layer.server`) exposes exactly these tools over JSON-RPC
stdio, and the in-process client path dispatches against the same registry -- so
a tool cannot behave differently depending on which transport reached it.

Every tool declares four things:

``input_schema``
    A JSON Schema validated *before* the handler runs. Invalid arguments raise
    :class:`~nexus.errors.ToolValidationError` and never reach domain code.

``required_scopes``
    Capability scopes the calling principal must hold. Enforced here rather
    than inside handlers, so authorisation cannot be forgotten in a new tool.

``risk``
    Blast radius. Tools at or above the configured HITL threshold are routed
    through the approval gate instead of executing directly.

``read_only``
    Whether the tool can mutate anything. Read-only tools are safe for the agent
    to call autonomously; the rest become :class:`ProposedAction` objects.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from nexus.errors import (
    PermissionDeniedError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
)
from nexus.observability import get_logger, span
from nexus.observability.metrics import METRICS
from nexus.schemas.common import RiskTier
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)


@dataclass
class ToolContext:
    """Everything a tool handler is allowed to know about its caller."""

    principal: Principal
    #: Optional service handles injected by the composition root (e.g. the
    #: retriever for the knowledge-search tool). Keeps handlers free of imports
    #: from outer layers.
    services: dict[str, Any] = field(default_factory=dict)

    @property
    def tenant_id(self) -> str:
        return self.principal.tenant_id


ToolHandler = Callable[[dict[str, Any], ToolContext], dict[str, Any]]


@dataclass(frozen=True)
class ToolDefinition:
    """A registered enterprise tool."""

    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    required_scopes: tuple[str, ...] = ("tools:invoke",)
    risk: RiskTier = RiskTier.LOW
    read_only: bool = True

    def mcp_descriptor(self) -> dict[str, Any]:
        """The ``tools/list`` entry for this tool."""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": not self.read_only and self.risk
                in (RiskTier.HIGH, RiskTier.CRITICAL),
                "riskTier": self.risk.value,
                "requiredScopes": list(self.required_scopes),
            },
        }


@dataclass
class ToolResult:
    """Normalised tool outcome returned to the agent runtime."""

    tool_name: str
    ok: bool
    result: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = 0.0


class ToolRegistry:
    """Holds tool definitions and executes them under validation + authorisation."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    # --- Registration -------------------------------------------------------
    def register(self, definition: ToolDefinition) -> None:
        """Add a tool, rejecting a malformed schema at registration time."""
        try:
            Draft202012Validator.check_schema(definition.input_schema)
        except Exception as exc:
            raise ToolValidationError(
                f"Tool '{definition.name}' has an invalid input schema: {exc}",
                tool=definition.name,
            ) from exc
        self._tools[definition.name] = definition
        log.debug("tool.registered", tool=definition.name, risk=definition.risk.value)

    def get(self, name: str) -> ToolDefinition:
        definition = self._tools.get(name)
        if definition is None:
            raise ToolNotFoundError(
                f"Unknown tool '{name}'", tool=name, known_tools=sorted(self._tools)
            )
        return definition

    def names(self) -> list[str]:
        return sorted(self._tools)

    def definitions(self) -> list[ToolDefinition]:
        return [self._tools[n] for n in sorted(self._tools)]

    def descriptors(self, principal: Principal | None = None) -> list[dict[str, Any]]:
        """``tools/list`` payload, filtered to what ``principal`` may invoke."""
        out: list[dict[str, Any]] = []
        for definition in self.definitions():
            if principal is not None and not all(
                principal.has_scope(s) for s in definition.required_scopes
            ):
                continue
            out.append(definition.mcp_descriptor())
        return out

    # --- Execution ----------------------------------------------------------
    def validate_arguments(self, name: str, arguments: dict[str, Any]) -> None:
        """Validate ``arguments`` against the tool schema (raises on failure)."""
        definition = self.get(name)
        validator = Draft202012Validator(definition.input_schema)
        errors = sorted(validator.iter_errors(arguments or {}), key=lambda e: list(e.path))
        if errors:
            raise ToolValidationError(
                f"Invalid arguments for tool '{name}': {_describe(errors[0])}",
                tool=name,
                violations=[_describe(e) for e in errors[:5]],
            )

    def authorize(self, name: str, principal: Principal) -> None:
        """Assert ``principal`` holds every scope the tool requires."""
        definition = self.get(name)
        missing = [s for s in definition.required_scopes if not principal.has_scope(s)]
        if missing:
            raise PermissionDeniedError(
                f"Principal may not invoke tool '{name}'",
                tool=name,
                missing_scopes=missing,
                principal_id=principal.principal_id,
            )

    def call(
        self, name: str, arguments: dict[str, Any], context: ToolContext
    ) -> ToolResult:
        """Authorise, validate and execute a tool call.

        Returns a :class:`ToolResult` rather than raising for *handler* failures,
        so one bad tool call degrades a single plan step instead of aborting the
        whole agent run. Authorisation and validation failures still raise,
        because those are caller errors worth surfacing immediately.
        """
        definition = self.get(name)
        self.authorize(name, context.principal)
        self.validate_arguments(name, arguments)

        started = time.perf_counter()
        with span("tool.call", tool=name, risk=definition.risk.value):
            try:
                payload = definition.handler(arguments or {}, context)
                latency_ms = (time.perf_counter() - started) * 1000.0
                METRICS.increment("tool_calls_total", tool=name, result="ok")
                METRICS.observe("tool_latency_ms", latency_ms, tool=name)
                log.info(
                    "tool.ok",
                    tool=name,
                    tenant_id=context.tenant_id,
                    latency_ms=round(latency_ms, 3),
                )
                return ToolResult(
                    tool_name=name, ok=True, result=payload, latency_ms=round(latency_ms, 3)
                )
            except ToolExecutionError as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                METRICS.increment("tool_calls_total", tool=name, result="error")
                log.warning("tool.failed", tool=name, error=exc.message)
                return ToolResult(
                    tool_name=name,
                    ok=False,
                    error=exc.message,
                    latency_ms=round(latency_ms, 3),
                )
            except Exception as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                METRICS.increment("tool_calls_total", tool=name, result="error")
                log.error("tool.crashed", tool=name, error=str(exc)[:300])
                return ToolResult(
                    tool_name=name,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    latency_ms=round(latency_ms, 3),
                )


def _describe(error: ValidationError) -> str:
    """Human-readable JSON Schema violation."""
    location = "/".join(str(p) for p in error.path) or "<root>"
    return f"{location}: {error.message}"


def build_registry(services: dict[str, Any] | None = None) -> ToolRegistry:
    """Compose the default enterprise tool registry.

    ``services`` is threaded into :class:`ToolContext` at call time by the
    client, not captured here, so one registry can serve many principals.
    """
    from nexus.mcp_layer.tools import estimator, knowledge, permitting

    registry = ToolRegistry()
    for definition in (
        *permitting.definitions(),
        *knowledge.definitions(),
        *estimator.definitions(),
    ):
        registry.register(definition)
    return registry
