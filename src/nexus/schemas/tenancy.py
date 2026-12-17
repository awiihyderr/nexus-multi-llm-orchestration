"""Tenant and principal contracts for the multi-tenant foundation."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field


class TenantRecord(BaseModel):
    """A customer organisation. Every row of every store is scoped by ``tenant_id``."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(description="Stable slug, e.g. 'acme-engineering'.")
    name: str
    budget_usd: float = Field(description="Hard spend ceiling for this tenant, in USD.")
    rpm_quota: int = Field(default=60, description="Requests-per-minute quota.")
    allowed_groups: list[str] = Field(
        default_factory=list,
        description="Document ACL groups this tenant's users may ever see.",
    )
    data_residency: str = Field(default="us", description="Informational residency tag.")
    active: bool = True


class Principal(BaseModel):
    """The authenticated caller: who they are, which tenant, and what they may do.

    Resolved from the ``X-API-Key`` header and attached to the request state. All
    downstream authorisation (ACL filtering, tool permission checks, approval
    authority) reads this object -- never raw headers.
    """

    model_config = ConfigDict(frozen=True)

    principal_id: str
    tenant_id: str
    display_name: str
    role: str = Field(description="e.g. 'engineer', 'permitting_officer', 'admin'.")
    groups: list[str] = Field(
        default_factory=list, description="ACL groups used to filter retrievable documents."
    )
    scopes: list[str] = Field(
        default_factory=list,
        description="Capability scopes, e.g. 'agents:run', 'approvals:decide', 'tools:invoke'.",
    )
    authenticated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def has_scope(self, scope: str) -> bool:
        """Scope check with ``*`` wildcard support for admin keys."""
        return "*" in self.scopes or scope in self.scopes

    def can_read_group(self, group: str) -> bool:
        return group in self.groups or "*" in self.groups
