"""Request middleware: correlation IDs, trace binding and access logging.

Every inbound request is wrapped in a :class:`~nexus.observability.tracing.TraceContext`
bound as a context variable, so:

* every log line emitted anywhere beneath the request -- gateway, retriever,
  tool, graph node -- automatically carries the same ``trace_id`` and
  ``request_id`` without threading them through call signatures;
* the response echoes those identifiers in headers, so a client can quote an id
  when reporting a problem and it can be grepped straight out of the logs;
* an inbound ``X-Request-ID`` is honoured, which is what lets a trace span a
  gateway or another upstream service.
"""

from __future__ import annotations

import time
from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from nexus.observability import get_logger
from nexus.observability.metrics import METRICS
from nexus.observability.tracing import new_trace, trace_scope

log = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
TRACE_ID_HEADER = "X-Trace-ID"


class TracingMiddleware(BaseHTTPMiddleware):
    """Bind a trace context to each request and emit a structured access log."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        inbound_request_id = request.headers.get(REQUEST_ID_HEADER)
        inbound_trace_id = request.headers.get(TRACE_ID_HEADER)
        trace = new_trace(request_id=inbound_request_id, trace_id=inbound_trace_id)
        request.state.trace = trace

        started = time.perf_counter()
        with trace_scope(trace):
            try:
                response = await call_next(request)
            except Exception:
                duration_ms = (time.perf_counter() - started) * 1000.0
                METRICS.increment(
                    "http_requests_total", path=request.url.path, status="500"
                )
                log.exception(
                    "http.error",
                    method=request.method,
                    path=request.url.path,
                    duration_ms=round(duration_ms, 3),
                )
                raise

            duration_ms = (time.perf_counter() - started) * 1000.0

        response.headers[REQUEST_ID_HEADER] = trace.request_id
        response.headers[TRACE_ID_HEADER] = trace.trace_id
        response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"

        METRICS.increment(
            "http_requests_total", path=request.url.path, status=str(response.status_code)
        )
        METRICS.observe("http_duration_ms", duration_ms, path=request.url.path)

        # Health checks would otherwise dominate the log at INFO.
        level = log.debug if request.url.path.startswith("/health") else log.info
        level(
            "http.request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round(duration_ms, 3),
            tenant_id=getattr(getattr(request.state, "principal", None), "tenant_id", None),
        )
        return response
