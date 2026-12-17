"""Permitting and building-code lookup tools.

Two tools:

``lookup_building_code``
    Read-only lookup against a local, versioned code/jurisdiction table. Returns
    requirements with their citation metadata so an agent answer built on a tool
    result is as auditable as one built on retrieval.

``submit_permit_application``
    The system's canonical **high-risk, side-effecting** tool. It is registered
    with ``read_only=False`` and ``risk=HIGH``, which is what makes the agent
    route it through the human approval gate instead of calling it. The handler
    itself only ever runs *after* a human decision has been recorded.

The code table is synthetic, local data -- no external permitting system is
contacted. Its shape mirrors what a real jurisdiction API returns, so swapping
in a live connector is confined to :func:`_lookup`.
"""

from __future__ import annotations

import hashlib
from typing import Any

from nexus.errors import ToolExecutionError
from nexus.mcp_layer.registry import ToolContext, ToolDefinition
from nexus.schemas.common import RiskTier

# --- Synthetic jurisdiction / code table ------------------------------------
# jurisdiction -> topic -> requirement record
_CODE_TABLE: dict[str, dict[str, dict[str, Any]]] = {
    "travis-county-tx": {
        "setbacks": {
            "requirement": (
                "Commercial Services district: minimum front setback 10 ft, "
                "interior side 5 ft, rear 10 ft. Maximum building height 60 ft."
            ),
            "code_reference": "Travis County LDC Sec. 25-2-492",
            "source_doc": "PERM-115",
            "source_section": "2 Commercial Services District",
            "version": "v3.0",
            "effective_date": "2026-01-01",
        },
        "height": {
            "requirement": (
                "Downtown Mixed Use permits 120 ft outside the Capitol View "
                "Corridor overlay; within the overlay the corridor governs."
            ),
            "code_reference": "Travis County LDC Sec. 25-2-531",
            "source_doc": "PERM-115",
            "source_section": "4 Downtown Mixed Use",
            "version": "v3.0",
            "effective_date": "2026-01-01",
        },
        "submittal": {
            "requirement": (
                "Complete commercial submittal requires the signed application, "
                "two sealed construction document sets, the structural "
                "calculation package, the energy compliance report, a site plan "
                "showing drainage, and proof of contractor registration."
            ),
            "code_reference": "Travis County Permit Procedures 4.1",
            "source_doc": "PERM-101",
            "source_section": "2 Required Submittal Documents",
            "version": "v4.2",
            "effective_date": "2026-03-15",
        },
        "review_timeline": {
            "requirement": (
                "Initial commercial plan review completes within 15 business "
                "days; resubmittal within 10 business days; expedited review "
                "within 7 business days for an additional 1,500 USD fee."
            ),
            "code_reference": "Travis County Permit Procedures 6.2",
            "source_doc": "PERM-101",
            "source_section": "3 Review Timelines",
            "version": "v4.2",
            "effective_date": "2026-03-15",
        },
        "inspections": {
            "requirement": (
                "Inspection sequence: temporary power, foundation reinforcing "
                "before pour, framing, mechanical rough-in, insulation, final. "
                "A failed inspection must be re-requested within 30 days or the "
                "permit lapses."
            ),
            "code_reference": "Travis County Permit Procedures 9.4",
            "source_doc": "PERM-101",
            "source_section": "6 Inspection Sequence",
            "version": "v4.2",
            "effective_date": "2026-03-15",
        },
    },
    "city-of-austin-tx": {
        "setbacks": {
            "requirement": (
                "General Office district: minimum front setback 25 ft, rear 20 "
                "ft, maximum height 40 ft, maximum FAR 0.8:1."
            ),
            "code_reference": "Austin LDC 25-2-Subchapter E",
            "source_doc": "PERM-115",
            "source_section": "3 General Office District",
            "version": "v3.0",
            "effective_date": "2026-01-01",
        },
        "compatibility": {
            "requirement": (
                "Abutting a residential district: no structure above 30 ft "
                "within 50 ft of the shared property line, none above 40 ft "
                "within 100 ft."
            ),
            "code_reference": "Austin LDC 25-2-1051",
            "source_doc": "PERM-115",
            "source_section": "5 Compatibility Standards",
            "version": "v3.0",
            "effective_date": "2026-01-01",
        },
    },
}

JURISDICTIONS = sorted(_CODE_TABLE)
TOPICS = sorted({t for topics in _CODE_TABLE.values() for t in topics})

#: Natural-language phrases that identify each jurisdiction. Callers say
#: "Travis County", not "travis-county-tx", so the mapping has to be explicit --
#: splitting the slug on "-" would match on useless tokens like "city".
JURISDICTION_ALIASES: dict[str, tuple[str, ...]] = {
    "travis-county-tx": ("travis county", "travis", "unincorporated travis"),
    "city-of-austin-tx": ("city of austin", "austin"),
}

#: Jurisdiction assumed when the request names none.
DEFAULT_JURISDICTION = "travis-county-tx"


def resolve_jurisdiction(text: str, default: str = DEFAULT_JURISDICTION) -> str:
    """Identify the jurisdiction a free-text request refers to.

    Longest alias first, so "city of austin" wins over the bare "austin".
    """
    lowered = text.lower()
    candidates: list[tuple[int, str]] = [
        (len(alias), slug)
        for slug, aliases in JURISDICTION_ALIASES.items()
        for alias in aliases
        if alias in lowered
    ]
    if not candidates:
        return default
    return max(candidates)[1]


def available_topics(jurisdiction: str) -> list[str]:
    """Topics the code table actually holds for ``jurisdiction``.

    Exported so an agent can constrain its own tool arguments to combinations
    that exist, instead of proposing a lookup that is guaranteed to fail.
    """
    return sorted(_CODE_TABLE.get(jurisdiction, {}))


def _lookup(jurisdiction: str, topic: str) -> dict[str, Any]:
    """Resolve one (jurisdiction, topic) pair from the local code table."""
    topics = _CODE_TABLE.get(jurisdiction)
    if topics is None:
        raise ToolExecutionError(
            f"No code data loaded for jurisdiction '{jurisdiction}'",
            jurisdiction=jurisdiction,
            available=JURISDICTIONS,
        )
    record = topics.get(topic)
    if record is None:
        raise ToolExecutionError(
            f"No '{topic}' requirement recorded for '{jurisdiction}'",
            jurisdiction=jurisdiction,
            topic=topic,
            available_topics=sorted(topics),
        )
    return record


def lookup_building_code(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    """Look up a code requirement for a jurisdiction and topic."""
    jurisdiction = str(arguments["jurisdiction"]).strip().lower()
    topic = str(arguments["topic"]).strip().lower()
    record = _lookup(jurisdiction, topic)
    return {
        "jurisdiction": jurisdiction,
        "topic": topic,
        "requirement": record["requirement"],
        "code_reference": record["code_reference"],
        "citation": {
            "doc_id": record["source_doc"],
            "section": record["source_section"],
            "version": record["version"],
        },
        "effective_date": record["effective_date"],
        "retrieved_for_tenant": context.tenant_id,
        "data_source": "local_synthetic_code_table",
    }


def _confirmation_number(jurisdiction: str, project_ref: str) -> str:
    """Stable confirmation number.

    Uses a cryptographic digest rather than :func:`hash`, whose string hashing
    is randomised per process -- the same submittal must always produce the same
    confirmation number so the approval audit trail is reproducible.
    """
    digest = hashlib.sha256(f"{jurisdiction}|{project_ref}".encode("utf-8")).hexdigest()
    serial = int(digest[:8], 16) % 1_000_000
    return f"PMT-{jurisdiction[:4].upper()}-{serial:06d}"


def submit_permit_application(
    arguments: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    """Record a permit submittal.

    High-risk and *not* read-only: in normal operation the agent never calls
    this directly. The approval gate converts it into a pending
    :class:`~nexus.schemas.approvals.ProposedAction`, and this handler executes
    only once a human has approved (or approved an edited payload).

    No external system is contacted -- the submission is recorded against the
    mock connector, which is the behaviour a real integration would wrap.
    """
    project_ref = str(arguments["project_ref"]).strip()
    jurisdiction = str(arguments["jurisdiction"]).strip().lower()
    valuation = float(arguments["declared_valuation_usd"])
    documents: list[str] = list(arguments.get("documents", []))

    required = {
        "signed_application",
        "construction_documents",
        "structural_calculations",
        "site_plan",
    }
    missing = sorted(required - set(documents))
    if missing:
        raise ToolExecutionError(
            "Submittal is incomplete; the jurisdiction would reject it",
            missing_documents=missing,
            supplied_documents=documents,
        )

    # Fee model mirrors PERM-101 Section 4.
    fee = max(650.0, round(valuation * 0.0085, 2))
    review_fee = round(fee * 0.65, 2)
    return {
        "status": "submitted",
        "confirmation_number": _confirmation_number(jurisdiction, project_ref),
        "project_ref": project_ref,
        "jurisdiction": jurisdiction,
        "declared_valuation_usd": valuation,
        "permit_fee_usd": fee,
        "plan_review_fee_usd": review_fee,
        "total_due_usd": round(fee + review_fee, 2),
        "expected_review_business_days": 15,
        "submitted_by_tenant": context.tenant_id,
        "target_system": "sharepoint_mock/permitting-portal",
        "note": "Recorded against the local mock connector; no external portal was contacted.",
    }


def definitions() -> list[ToolDefinition]:
    """Tool definitions contributed by this module."""
    return [
        ToolDefinition(
            name="lookup_building_code",
            title="Building code / jurisdiction lookup",
            description=(
                "Look up a codified requirement (setbacks, height, submittal "
                "contents, review timelines, inspections) for a jurisdiction. "
                "Returns the requirement text plus its code reference and "
                "document version for citation."
            ),
            input_schema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": False,
                "required": ["jurisdiction", "topic"],
                "properties": {
                    "jurisdiction": {
                        "type": "string",
                        "description": "Jurisdiction slug.",
                        "enum": JURISDICTIONS,
                    },
                    "topic": {
                        "type": "string",
                        "description": "Requirement topic to look up.",
                        "enum": TOPICS,
                    },
                },
            },
            handler=lookup_building_code,
            required_scopes=("tools:invoke",),
            risk=RiskTier.LOW,
            read_only=True,
        ),
        ToolDefinition(
            name="submit_permit_application",
            title="Submit a permit application (high risk)",
            description=(
                "Submit a commercial permit application to a jurisdiction. "
                "HIGH RISK and irreversible: this tool must pass the "
                "human-in-the-loop approval gate before execution."
            ),
            input_schema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": False,
                "required": ["project_ref", "jurisdiction", "declared_valuation_usd"],
                "properties": {
                    "project_ref": {"type": "string", "minLength": 3, "maxLength": 120},
                    "jurisdiction": {"type": "string", "enum": JURISDICTIONS},
                    "declared_valuation_usd": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1_000_000_000,
                    },
                    "documents": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 20,
                        "description": "Submittal document keys included in the package.",
                    },
                    "expedited": {"type": "boolean", "default": False},
                    "notes": {"type": "string", "maxLength": 2000},
                },
            },
            handler=submit_permit_application,
            required_scopes=("tools:invoke",),
            risk=RiskTier.HIGH,
            read_only=False,
        ),
    ]
