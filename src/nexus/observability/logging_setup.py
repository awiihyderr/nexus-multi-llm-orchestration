"""Structured JSON logging with automatic trace/tenant enrichment.

``structlog`` is configured once; a processor injects the ambient
:class:`~nexus.observability.tracing.TraceContext` fields into every event so
correlation IDs never have to be threaded through call signatures.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, MutableMapping

import structlog

from nexus.observability.tracing import current_trace

_CONFIGURED = False


def _inject_trace(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: merge ambient trace identifiers into the event."""
    ctx = current_trace()
    if ctx is not None:
        for key, value in ctx.log_fields().items():
            event_dict.setdefault(key, value)
    return event_dict


def _add_service(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    event_dict.setdefault("service", "nexus")
    return event_dict


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    """Idempotently configure process-wide structured logging."""
    global _CONFIGURED
    from nexus.config import get_settings

    settings = get_settings()
    level = (level or settings.log_level).upper()
    fmt = fmt or settings.log_format

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if fmt == "json"
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _add_service,
            _inject_trace,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level)),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )
    logging.basicConfig(level=getattr(logging, level), stream=sys.stderr, force=True)
    # Third-party noise reduction.
    for noisy in ("httpx", "httpcore", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound structured logger, configuring logging on first use."""
    if not _CONFIGURED:
        configure_logging()
    return structlog.get_logger(name)
