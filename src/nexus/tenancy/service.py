"""Tenant resolution, scope checks and quota enforcement."""

from __future__ import annotations

from nexus.errors import (
    AuthenticationError,
    PermissionDeniedError,
    QuotaExceededError,
)
from nexus.observability import get_logger
from nexus.persistence.db import Database, get_database
from nexus.persistence.repositories import ApiKeyRepository, TenantRepository, UsageLedger
from nexus.schemas.tenancy import Principal, TenantRecord

log = get_logger(__name__)


class TenancyService:
    """Facade over tenant/principal lookups used by the API dependency layer."""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_database()
        self.tenants = TenantRepository(self.db)
        self.keys = ApiKeyRepository(self.db)
        self.ledger = UsageLedger(self.db)

    # --- Authentication -----------------------------------------------------
    def authenticate(self, api_key: str | None) -> Principal:
        """Resolve an API key to a :class:`Principal`.

        Raises :class:`AuthenticationError` for a missing/unknown key and
        :class:`PermissionDeniedError` when the owning tenant is deactivated.
        """
        if not api_key:
            raise AuthenticationError("Missing X-API-Key header")

        principal = self.keys.resolve(api_key)
        if principal is None:
            log.warning("auth.rejected", reason="unknown_api_key")
            raise AuthenticationError("Invalid API key")

        tenant = self.tenants.find(principal.tenant_id)
        if tenant is None or not tenant.active:
            raise PermissionDeniedError(
                "Tenant is not active", tenant_id=principal.tenant_id
            )

        log.debug(
            "auth.ok",
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            role=principal.role,
        )
        return principal

    # --- Authorisation ------------------------------------------------------
    @staticmethod
    def require_scope(principal: Principal, scope: str) -> None:
        """Assert the principal holds ``scope``, else raise 403."""
        if not principal.has_scope(scope):
            raise PermissionDeniedError(
                f"Principal lacks required scope '{scope}'",
                principal_id=principal.principal_id,
                required_scope=scope,
                held_scopes=principal.scopes,
            )

    def tenant_for(self, principal: Principal) -> TenantRecord:
        return self.tenants.get(principal.tenant_id)

    # --- Quotas -------------------------------------------------------------
    def enforce_rate_quota(self, principal: Principal) -> None:
        """Reject the request if the tenant exceeded its requests-per-minute quota."""
        tenant = self.tenant_for(principal)
        used = self.ledger.recent_request_count(tenant.tenant_id, window_seconds=60)
        if used >= tenant.rpm_quota:
            raise QuotaExceededError(
                "Tenant request quota exceeded",
                tenant_id=tenant.tenant_id,
                rpm_quota=tenant.rpm_quota,
                observed=used,
            )

    def quota_snapshot(self, tenant_id: str) -> dict[str, float | int | str]:
        """Per-tenant budget/quota view for the admin endpoint and demo UI."""
        tenant = self.tenants.get(tenant_id)
        spent = self.ledger.tenant_spend_usd(tenant_id)
        return {
            "tenant_id": tenant.tenant_id,
            "name": tenant.name,
            "budget_usd": round(tenant.budget_usd, 6),
            "spent_usd": round(spent, 8),
            "remaining_usd": round(max(0.0, tenant.budget_usd - spent), 8),
            "utilisation_pct": round(
                100.0 * spent / tenant.budget_usd if tenant.budget_usd else 0.0, 4
            ),
            "rpm_quota": tenant.rpm_quota,
            "rpm_used_last_60s": self.ledger.recent_request_count(tenant_id),
            "data_residency": tenant.data_residency,
        }
