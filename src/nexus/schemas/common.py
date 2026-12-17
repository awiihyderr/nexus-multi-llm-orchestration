"""Shared enumerations and primitives."""

from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    """Workload classes the router uses to pick a model.

    The taxonomy is deliberately capability-shaped rather than domain-shaped:
    routing cares about *what kind of thinking* a step needs, not which business
    vertical asked for it.
    """

    CLASSIFICATION = "classification"
    """Short, cheap, deterministic labelling (intent/route decisions)."""

    EXTRACTION = "extraction"
    """Pull structured fields out of supplied text; low creativity."""

    SUMMARIZATION = "summarization"
    """Condense supplied context; mid-length output."""

    REASONING = "reasoning"
    """Multi-step analysis where answer quality dominates cost."""

    DRAFTING = "drafting"
    """Long-form generation of documents/SOPs."""

    VALIDATION = "validation"
    """Adversarial cross-check of another model's output."""

    CODE = "code"
    """Code or structured-config generation."""


class ExecutionPattern(StrEnum):
    """How a multi-model step is executed by the orchestrator."""

    INDEPENDENT = "independent"
    """One model, one call."""

    PARALLEL = "parallel"
    """N models fan out concurrently on the same prompt; all results returned."""

    SEQUENTIAL = "sequential"
    """Model output is piped into the next model as refinement input."""

    COLLABORATIVE = "collaborative"
    """Parallel generation, then a validator model adjudicates and synthesises."""


class LatencyClass(StrEnum):
    """Caller-declared latency tolerance, used as a routing constraint."""

    REALTIME = "realtime"
    STANDARD = "standard"
    BATCH = "batch"


class RiskTier(StrEnum):
    """Blast radius of a proposed action; drives the HITL gate."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AgentRole(StrEnum):
    """Named agents in the multi-agent graph."""

    PLANNER = "planner"
    SUPERVISOR = "supervisor"
    ARCHITECTURE = "architecture_specialist"
    ENGINEERING = "engineering_specialist"
    PERMITTING = "permitting_specialist"
    SOP = "sop_specialist"
    VALIDATOR = "validator"
