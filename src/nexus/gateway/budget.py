"""Pre-flight budget enforcement.

Three independent guards, all evaluated *before* a request can leave the
process. Each one is a hard stop, not a warning:

1. **Per-request ceiling** - worst-case cost of this single call.
2. **Per-tenant ceiling** - tenant's lifetime spend from the ledger.
3. **Global ceiling** - installation-wide spend (the ``$1.00`` hard cap).

The guard reasons about *worst-case* cost (prompt tokens + the clamped
``max_output_tokens`` at full price), never the expected cost, so a
longer-than-expected completion can never push spend past a limit.

Mock and cache-hit responses bypass the guard entirely because they are
provably free -- that is what lets the test suite run unbounded times at $0.00.
"""

from __future__ import annotations

from dataclasses import dataclass

from nexus.errors import BudgetExceededError
from nexus.observability import get_logger
from nexus.observability.metrics import METRICS
from nexus.persistence.repositories import TenantRepository, UsageLedger
from nexus.schemas.llm import ModelSpec

log = get_logger(__name__)


@dataclass(frozen=True)
class BudgetVerdict:
    """Outcome of a pre-flight check (the allowed path; denials raise)."""

    allowed: bool
    worst_case_usd: float
    tenant_spent_usd: float
    tenant_budget_usd: float
    global_spent_usd: float
    global_budget_usd: float
    headroom_usd: float

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "allowed": self.allowed,
            "worst_case_usd": round(self.worst_case_usd, 8),
            "tenant_spent_usd": round(self.tenant_spent_usd, 8),
            "tenant_budget_usd": round(self.tenant_budget_usd, 6),
            "global_spent_usd": round(self.global_spent_usd, 8),
            "global_budget_usd": round(self.global_budget_usd, 6),
            "headroom_usd": round(self.headroom_usd, 8),
        }


class BudgetGuard:
    """Enforces per-request, per-tenant and global USD ceilings."""

    def __init__(
        self,
        ledger: UsageLedger,
        tenants: TenantRepository,
        *,
        global_budget_usd: float,
        max_cost_per_request_usd: float,
        default_tenant_budget_usd: float,
    ) -> None:
        self.ledger = ledger
        self.tenants = tenants
        self.global_budget_usd = global_budget_usd
        self.max_cost_per_request_usd = max_cost_per_request_usd
        self.default_tenant_budget_usd = default_tenant_budget_usd

    # --- Limits -------------------------------------------------------------
    def tenant_budget(self, tenant_id: str) -> float:
        """Tenant's configured ceiling, falling back to the global default."""
        tenant = self.tenants.find(tenant_id)
        return tenant.budget_usd if tenant else self.default_tenant_budget_usd

    def request_ceiling(self, tenant_id: str) -> float:
        """The effective per-call ceiling: the tightest of all three limits."""
        tenant_headroom = max(
            0.0, self.tenant_budget(tenant_id) - self.ledger.tenant_spend_usd(tenant_id)
        )
        global_headroom = max(0.0, self.global_budget_usd - self.ledger.global_spend_usd())
        return min(self.max_cost_per_request_usd, tenant_headroom, global_headroom)

    # --- Enforcement --------------------------------------------------------
    def check(
        self,
        *,
        tenant_id: str,
        spec: ModelSpec,
        prompt_tokens: int,
        max_output_tokens: int,
        billable: bool = True,
    ) -> BudgetVerdict:
        """Authorise one upstream call, or raise :class:`BudgetExceededError`.

        Args:
            tenant_id: owning tenant (ledger scope).
            spec: the model that would be called (supplies pricing).
            prompt_tokens: estimated prompt size.
            max_output_tokens: clamped completion ceiling.
            billable: ``False`` for mock/cache paths, which skip all ceilings.
        """
        worst_case = spec.worst_case_cost_usd(prompt_tokens, max_output_tokens)
        tenant_spent = self.ledger.tenant_spend_usd(tenant_id)
        tenant_budget = self.tenant_budget(tenant_id)
        global_spent = self.ledger.global_spend_usd()

        verdict = BudgetVerdict(
            allowed=True,
            worst_case_usd=worst_case,
            tenant_spent_usd=tenant_spent,
            tenant_budget_usd=tenant_budget,
            global_spent_usd=global_spent,
            global_budget_usd=self.global_budget_usd,
            headroom_usd=min(
                self.max_cost_per_request_usd,
                tenant_budget - tenant_spent,
                self.global_budget_usd - global_spent,
            ),
        )

        if not billable or worst_case <= 0.0:
            # Free-tier, mock and cache paths cannot move the ledger.
            return verdict

        if worst_case > self.max_cost_per_request_usd:
            METRICS.increment("budget_denied_total", reason="per_request")
            raise BudgetExceededError(
                "Request exceeds the per-request cost ceiling",
                guard="per_request",
                model_id=spec.model_id,
                worst_case_usd=round(worst_case, 8),
                limit_usd=self.max_cost_per_request_usd,
            )

        if tenant_spent + worst_case > tenant_budget:
            METRICS.increment("budget_denied_total", reason="tenant")
            raise BudgetExceededError(
                "Request would exceed the tenant budget",
                guard="tenant",
                tenant_id=tenant_id,
                spent_usd=round(tenant_spent, 8),
                worst_case_usd=round(worst_case, 8),
                limit_usd=tenant_budget,
            )

        if global_spent + worst_case > self.global_budget_usd:
            METRICS.increment("budget_denied_total", reason="global")
            raise BudgetExceededError(
                "Request would exceed the global installation budget",
                guard="global",
                spent_usd=round(global_spent, 8),
                worst_case_usd=round(worst_case, 8),
                limit_usd=self.global_budget_usd,
            )

        log.debug(
            "budget.allowed",
            tenant_id=tenant_id,
            model=spec.model_id,
            worst_case_usd=round(worst_case, 8),
            headroom_usd=round(verdict.headroom_usd, 8),
        )
        return verdict

    def snapshot(self) -> dict[str, float]:
        """Installation-wide spend view for the admin endpoint."""
        global_spent = self.ledger.global_spend_usd()
        return {
            "global_budget_usd": round(self.global_budget_usd, 6),
            "global_spent_usd": round(global_spent, 8),
            "global_remaining_usd": round(max(0.0, self.global_budget_usd - global_spent), 8),
            "live_spent_usd": round(self.ledger.live_spend_usd(), 8),
            "max_cost_per_request_usd": self.max_cost_per_request_usd,
        }
