"""Deterministic demo tenancy.

Two tenants with deliberately *disjoint* ACL groups so cross-tenant isolation is
demonstrable (and testable) rather than merely claimed:

* ``acme-engineering``      - architecture / engineering / SOP corpus
* ``globex-construction``   - permitting / construction corpus

Within ``acme-engineering`` there are three principals at different privilege
levels, which is what makes role-level ACL filtering observable: the same query
run as ``eng-lead`` and as ``contractor`` returns different citation sets.

API keys are plain strings here *because this is a local build* -- they are
stored only as SHA-256 digests, and the production path (OIDC / signed JWT) is
described in ``docs/ARCHITECTURE.md``.
"""

from __future__ import annotations

from typing import Any

from nexus.persistence.db import Database
from nexus.persistence.repositories import ApiKeyRepository, TenantRepository
from nexus.schemas.tenancy import TenantRecord

# --- Tenants ----------------------------------------------------------------

DEMO_TENANTS: list[TenantRecord] = [
    TenantRecord(
        tenant_id="acme-engineering",
        name="Acme Engineering Group",
        budget_usd=0.25,
        rpm_quota=60,
        allowed_groups=["eng-all", "eng-structural", "eng-leadership", "sop-authors"],
        data_residency="us",
    ),
    TenantRecord(
        tenant_id="globex-construction",
        name="Globex Construction Partners",
        budget_usd=0.10,
        rpm_quota=30,
        allowed_groups=["gx-permitting", "gx-field", "gx-leadership"],
        data_residency="eu",
    ),
]

# --- Principals / API keys --------------------------------------------------
# raw_key -> principal attributes. Scopes gate API capabilities; groups gate
# document visibility.

DEMO_API_KEYS: dict[str, dict[str, Any]] = {
    "nexus-demo-acme-lead": {
        "principal_id": "usr_acme_lead",
        "tenant_id": "acme-engineering",
        "display_name": "Dana Okonkwo (Engineering Lead)",
        "role": "eng-lead",
        "groups": ["eng-all", "eng-structural", "eng-leadership", "sop-authors"],
        "scopes": ["agents:run", "approvals:read", "approvals:decide", "tools:invoke", "rag:search"],
    },
    "nexus-demo-acme-engineer": {
        "principal_id": "usr_acme_engineer",
        "tenant_id": "acme-engineering",
        "display_name": "Sam Ortiz (Structural Engineer)",
        "role": "engineer",
        "groups": ["eng-all", "eng-structural"],
        "scopes": ["agents:run", "approvals:read", "tools:invoke", "rag:search"],
    },
    "nexus-demo-acme-contractor": {
        "principal_id": "usr_acme_contractor",
        "tenant_id": "acme-engineering",
        "display_name": "Jo Baptiste (External Contractor)",
        "role": "contractor",
        "groups": ["eng-all"],
        "scopes": ["agents:run", "rag:search"],
    },
    "nexus-demo-globex-permit": {
        "principal_id": "usr_globex_permit",
        "tenant_id": "globex-construction",
        "display_name": "Ravi Menon (Permitting Officer)",
        "role": "permitting_officer",
        "groups": ["gx-permitting", "gx-field"],
        "scopes": ["agents:run", "approvals:read", "approvals:decide", "tools:invoke", "rag:search"],
    },
    "nexus-demo-admin": {
        "principal_id": "usr_platform_admin",
        "tenant_id": "acme-engineering",
        "display_name": "Platform Admin",
        "role": "admin",
        "groups": ["*"],
        "scopes": ["*"],
    },
}


def seed_tenancy(db: Database) -> dict[str, int]:
    """Idempotently install demo tenants and API keys.

    Returns a count summary so the CLI can report what it wrote.
    """
    tenants = TenantRepository(db)
    keys = ApiKeyRepository(db)

    for tenant in DEMO_TENANTS:
        tenants.upsert(tenant)

    for raw_key, attrs in DEMO_API_KEYS.items():
        keys.register(raw_key=raw_key, **attrs)

    return {"tenants": len(DEMO_TENANTS), "api_keys": len(DEMO_API_KEYS)}
