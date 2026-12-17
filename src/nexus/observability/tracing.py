"""Lightweight trace/span propagation built on :mod:`contextvars`.

Design goals:

* every inbound request gets a ``request_id`` and a ``trace_id``;
* every meaningful unit of work (graph node, LLM call, retrieval, tool call) gets
  a timed ``span`` that inherits the trace and records its parent;
* the whole span tree is attached to the response so the demo UI and the eval
  harness can show per-step timings without an external collector.

The data model is deliberately OpenTelemetry-shaped (trace / span / parent /
attributes / duration) so swapping in a real OTLP exporter is a small change
confined to :func:`span`.
"""

from __future__ import annotations

import contextvars
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass
class Span:
    """A single timed step within a trace."""

    span_id: str
    name: str
    parent_id: str | None
    start_ms: float
    end_ms: float | None = None
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        end = self.end_ms if self.end_ms is not None else time.perf_counter() * 1000.0
        return round(end - self.start_ms, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "name": self.name,
            "parent_id": self.parent_id,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
        }


@dataclass
class TraceContext:
    """Root container for one logical operation (one API request / agent run)."""

    trace_id: str
    request_id: str
    tenant_id: str | None = None
    user_id: str | None = None
    spans: list[Span] = field(default_factory=list)
    _stack: list[str] = field(default_factory=list, repr=False)

    @property
    def current_span_id(self) -> str | None:
        return self._stack[-1] if self._stack else None

    def log_fields(self) -> dict[str, Any]:
        """Fields injected into every log line emitted inside this trace."""
        fields: dict[str, Any] = {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
        }
        if self.tenant_id:
            fields["tenant_id"] = self.tenant_id
        if self.user_id:
            fields["user_id"] = self.user_id
        if self.current_span_id:
            fields["span_id"] = self.current_span_id
        return fields

    def total_duration_ms(self) -> float:
        if not self.spans:
            return 0.0
        return round(max(s.duration_ms for s in self.spans), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "tenant_id": self.tenant_id,
            "spans": [s.to_dict() for s in self.spans],
        }


_trace_var: contextvars.ContextVar[TraceContext | None] = contextvars.ContextVar(
    "nexus_trace", default=None
)


def current_trace() -> TraceContext | None:
    """The trace bound to the current execution context, if any."""
    return _trace_var.get()


def new_trace(
    *,
    request_id: str | None = None,
    trace_id: str | None = None,
    tenant_id: str | None = None,
    user_id: str | None = None,
) -> TraceContext:
    """Create a trace context (does not bind it -- see :func:`trace_scope`)."""
    return TraceContext(
        trace_id=trace_id or _new_id("trc"),
        request_id=request_id or _new_id("req"),
        tenant_id=tenant_id,
        user_id=user_id,
    )


@contextmanager
def trace_scope(ctx: TraceContext) -> Iterator[TraceContext]:
    """Bind ``ctx`` as the ambient trace for the duration of the block."""
    token = _trace_var.set(ctx)
    try:
        yield ctx
    finally:
        _trace_var.reset(token)


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Record a timed span under the ambient trace.

    Safe to use with no active trace (becomes a no-op recorder), which keeps unit
    tests of inner components free of observability setup.
    """
    ctx = current_trace()
    started = time.perf_counter() * 1000.0
    sp = Span(
        span_id=_new_id("spn"),
        name=name,
        parent_id=ctx.current_span_id if ctx else None,
        start_ms=started,
        attributes=dict(attributes),
    )
    if ctx is not None:
        ctx.spans.append(sp)
        ctx._stack.append(sp.span_id)
    try:
        yield sp
    except Exception as exc:
        sp.status = "error"
        sp.attributes["error_type"] = type(exc).__name__
        sp.attributes["error"] = str(exc)[:300]
        raise
    finally:
        sp.end_ms = time.perf_counter() * 1000.0
        if ctx is not None and ctx._stack and ctx._stack[-1] == sp.span_id:
            ctx._stack.pop()
