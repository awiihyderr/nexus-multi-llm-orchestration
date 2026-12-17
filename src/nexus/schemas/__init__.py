"""Pydantic contracts shared across layers.

These models are the single source of truth for API request/response shapes,
LangGraph state payloads and persisted records. Keeping them in one package
means the FastAPI OpenAPI schema and the agent runtime can never drift.
"""

from nexus.schemas.agent import (
    AgentRunRequest,
    AgentRunResponse,
    AgentStepTrace,
    PlanStep,
    SpecialistFinding,
    ValidationReport,
)
from nexus.schemas.approvals import (
    ApprovalDecisionRequest,
    ApprovalRecord,
    ApprovalStatus,
    ProposedAction,
)
from nexus.schemas.common import (
    ExecutionPattern,
    LatencyClass,
    RiskTier,
    TaskType,
)
from nexus.schemas.llm import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    RoutingDecision,
    TokenUsage,
)
from nexus.schemas.rag import (
    Citation,
    DocumentACL,
    DocumentChunk,
    DocumentMeta,
    RetrievalHit,
    RetrievalResult,
)
from nexus.schemas.tenancy import Principal, TenantRecord

__all__ = [
    "AgentRunRequest",
    "AgentRunResponse",
    "AgentStepTrace",
    "ApprovalDecisionRequest",
    "ApprovalRecord",
    "ApprovalStatus",
    "ChatMessage",
    "Citation",
    "DocumentACL",
    "DocumentChunk",
    "DocumentMeta",
    "ExecutionPattern",
    "LLMRequest",
    "LLMResponse",
    "LatencyClass",
    "ModelSpec",
    "PlanStep",
    "Principal",
    "ProposedAction",
    "RetrievalHit",
    "RetrievalResult",
    "RiskTier",
    "RoutingDecision",
    "SpecialistFinding",
    "TaskType",
    "TenantRecord",
    "TokenUsage",
    "ValidationReport",
]
