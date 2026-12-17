"""Typed error hierarchy.

Every error carries a stable ``code`` so the API layer can map failures to HTTP
status codes and clients can branch on machine-readable values rather than
message strings.
"""

from __future__ import annotations

from typing import Any


class NexusError(Exception):
    """Base class for all application errors."""

    code: str = "nexus_error"
    http_status: int = 500

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the canonical API error envelope."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


# --- Configuration / wiring -------------------------------------------------


class ConfigurationError(NexusError):
    code = "configuration_error"
    http_status = 500


# --- Auth / tenancy ---------------------------------------------------------


class AuthenticationError(NexusError):
    code = "authentication_failed"
    http_status = 401


class PermissionDeniedError(NexusError):
    code = "permission_denied"
    http_status = 403


class TenantNotFoundError(NexusError):
    code = "tenant_not_found"
    http_status = 404


# --- Cost control -----------------------------------------------------------


class BudgetExceededError(NexusError):
    """Raised *before* any billable call when a guard would be breached."""

    code = "budget_exceeded"
    http_status = 402


class QuotaExceededError(NexusError):
    code = "quota_exceeded"
    http_status = 429


# --- Model gateway ----------------------------------------------------------


class ModelNotAvailableError(NexusError):
    code = "model_not_available"
    http_status = 503


class UpstreamLLMError(NexusError):
    """Non-retryable failure from the model provider."""

    code = "upstream_llm_error"
    http_status = 502


class UpstreamTransientError(UpstreamLLMError):
    """Retryable failure (timeout, 429, 5xx) - the retry policy will back off."""

    code = "upstream_transient_error"
    http_status = 503


class CircuitOpenError(NexusError):
    """The circuit breaker for this model/provider is open; fallback was used."""

    code = "circuit_open"
    http_status = 503


# --- Tools / MCP ------------------------------------------------------------


class ToolNotFoundError(NexusError):
    code = "tool_not_found"
    http_status = 404


class ToolValidationError(NexusError):
    code = "tool_validation_error"
    http_status = 422


class ToolExecutionError(NexusError):
    code = "tool_execution_error"
    http_status = 500


# --- Retrieval --------------------------------------------------------------


class RetrievalError(NexusError):
    code = "retrieval_error"
    http_status = 500


class GroundingError(NexusError):
    """An answer failed citation-grounding validation."""

    code = "grounding_error"
    http_status = 422


# --- Agent runtime / HITL ---------------------------------------------------


class WorkflowNotFoundError(NexusError):
    code = "workflow_not_found"
    http_status = 404


class ApprovalNotFoundError(NexusError):
    code = "approval_not_found"
    http_status = 404


class InvalidApprovalStateError(NexusError):
    code = "invalid_approval_state"
    http_status = 409
