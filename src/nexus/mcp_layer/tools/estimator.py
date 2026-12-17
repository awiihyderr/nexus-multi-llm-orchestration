"""Cost and schedule estimation tools.

Deterministic, auditable arithmetic -- not a model call. That distinction is the
point: an LLM should never be the thing that multiplies a rate by a quantity.
The agent's job is to choose the right scope items and explain the result; the
tool's job is to compute it reproducibly and declare its assumptions.

Every estimate returns an ``assumptions`` list and a ``confidence`` band so a
downstream answer can be honest about precision instead of presenting a point
estimate as fact.
"""

from __future__ import annotations

from typing import Any

from nexus.errors import ToolExecutionError
from nexus.mcp_layer.registry import ToolContext, ToolDefinition
from nexus.schemas.common import RiskTier

# --- Synthetic unit-rate card -----------------------------------------------
# scope_item -> (unit, unit_cost_usd, crew_days_per_unit)
_UNIT_RATES: dict[str, tuple[str, float, float]] = {
    "structural_steel_frame": ("tonne", 4200.0, 0.85),
    "reinforced_concrete_core": ("m3", 780.0, 0.35),
    "curtain_wall_facade": ("m2", 950.0, 0.08),
    "mep_rough_in": ("m2", 310.0, 0.05),
    "fire_protection": ("m2", 85.0, 0.02),
    "interior_fitout": ("m2", 620.0, 0.06),
    "site_works": ("m2", 145.0, 0.03),
    "permit_package_preparation": ("package", 42000.0, 12.0),
    "lateral_system_peer_review": ("package", 18000.0, 6.0),
    "design_review_cycle": ("cycle", 9500.0, 4.0),
}

SCOPE_ITEMS = sorted(_UNIT_RATES)

#: Share of direct cost added for preliminaries, overhead and profit.
PRELIMS_RATE = 0.12
OVERHEAD_PROFIT_RATE = 0.095
#: Contingency by declared design maturity.
CONTINGENCY_BY_STAGE: dict[str, float] = {
    "concept": 0.25,
    "schematic": 0.15,
    "detailed": 0.08,
    "tender": 0.05,
}
#: Productive crew days per calendar week.
CREW_DAYS_PER_WEEK = 5.0
EXPEDITE_MULTIPLIER = 1.35


def estimate_cost_schedule(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    """Estimate cost and duration for a list of scope items."""
    items: list[dict[str, Any]] = list(arguments["scope_items"])
    if not items:
        raise ToolExecutionError("scope_items must contain at least one entry")

    stage = str(arguments.get("design_stage", "schematic"))
    contingency_rate = CONTINGENCY_BY_STAGE.get(stage, 0.15)
    expedited = bool(arguments.get("expedited", False))
    parallel_crews = max(1, int(arguments.get("parallel_crews", 1)))

    lines: list[dict[str, Any]] = []
    direct_cost = 0.0
    crew_days = 0.0

    for entry in items:
        key = str(entry["item"])
        rate = _UNIT_RATES.get(key)
        if rate is None:
            raise ToolExecutionError(
                f"Unknown scope item '{key}'", item=key, known_items=SCOPE_ITEMS
            )
        unit, unit_cost, days_per_unit = rate
        quantity = float(entry["quantity"])
        if quantity <= 0:
            raise ToolExecutionError(f"Quantity for '{key}' must be positive", item=key)

        line_cost = unit_cost * quantity
        line_days = days_per_unit * quantity
        direct_cost += line_cost
        crew_days += line_days
        lines.append(
            {
                "item": key,
                "unit": unit,
                "quantity": quantity,
                "unit_cost_usd": unit_cost,
                "line_cost_usd": round(line_cost, 2),
                "crew_days": round(line_days, 2),
            }
        )

    prelims = direct_cost * PRELIMS_RATE
    overhead = (direct_cost + prelims) * OVERHEAD_PROFIT_RATE
    subtotal = direct_cost + prelims + overhead
    contingency = subtotal * contingency_rate
    total = subtotal + contingency
    if expedited:
        total *= EXPEDITE_MULTIPLIER

    duration_weeks = crew_days / (CREW_DAYS_PER_WEEK * parallel_crews)
    if expedited:
        # Expediting compresses the programme but not linearly.
        duration_weeks *= 0.8

    assumptions = [
        f"Unit rates from the FY2026 synthetic rate card ({len(SCOPE_ITEMS)} scope items).",
        f"Preliminaries at {PRELIMS_RATE:.0%} and overhead/profit at "
        f"{OVERHEAD_PROFIT_RATE:.1%} of direct cost.",
        f"Contingency at {contingency_rate:.0%} for '{stage}' design maturity.",
        f"Productivity of {CREW_DAYS_PER_WEEK:.0f} crew-days per week across "
        f"{parallel_crews} parallel crew(s).",
        "Excludes land, finance, statutory fees and client-direct supply.",
    ]
    if expedited:
        assumptions.append(
            f"Expedited delivery applies a {EXPEDITE_MULTIPLIER:.2f} cost multiplier "
            f"and a 0.80 programme factor."
        )

    confidence = {"concept": "low", "schematic": "medium", "detailed": "high", "tender": "high"}
    return {
        "currency": "USD",
        "design_stage": stage,
        "line_items": lines,
        "direct_cost_usd": round(direct_cost, 2),
        "preliminaries_usd": round(prelims, 2),
        "overhead_profit_usd": round(overhead, 2),
        "contingency_usd": round(contingency, 2),
        "contingency_rate": contingency_rate,
        "total_cost_usd": round(total, 2),
        "estimated_duration_weeks": round(duration_weeks, 1),
        "total_crew_days": round(crew_days, 1),
        "expedited": expedited,
        "confidence": confidence.get(stage, "medium"),
        "cost_range_usd": {
            "low": round(total * (1 - contingency_rate), 2),
            "high": round(total * (1 + contingency_rate), 2),
        },
        "assumptions": assumptions,
        "estimated_for_tenant": context.tenant_id,
    }


def definitions() -> list[ToolDefinition]:
    """Tool definitions contributed by this module."""
    return [
        ToolDefinition(
            name="estimate_cost_schedule",
            title="Cost and schedule estimator",
            description=(
                "Deterministically estimate construction cost and programme "
                "duration from scope items and quantities. Returns a line-item "
                "breakdown, a cost range, and the assumptions applied. Use this "
                "instead of reasoning about arithmetic directly."
            ),
            input_schema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": False,
                "required": ["scope_items"],
                "properties": {
                    "scope_items": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 20,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["item", "quantity"],
                            "properties": {
                                "item": {"type": "string", "enum": SCOPE_ITEMS},
                                "quantity": {"type": "number", "exclusiveMinimum": 0},
                            },
                        },
                    },
                    "design_stage": {
                        "type": "string",
                        "enum": sorted(CONTINGENCY_BY_STAGE),
                        "default": "schematic",
                        "description": "Design maturity; sets the contingency rate.",
                    },
                    "parallel_crews": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 1,
                    },
                    "expedited": {"type": "boolean", "default": False},
                },
            },
            handler=estimate_cost_schedule,
            required_scopes=("tools:invoke",),
            risk=RiskTier.LOW,
            read_only=True,
        ),
    ]
