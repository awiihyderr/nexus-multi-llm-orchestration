"""Persistence layer: SQLite today, PostgreSQL-ready by design.

Every table is keyed or indexed by ``tenant_id`` and every repository method
takes a tenant scope, so tenant isolation is enforced at the data-access
boundary rather than relied upon in business logic.
"""

from nexus.persistence.db import Database, get_database, reset_database
from nexus.persistence.repositories import (
    ApiKeyRepository,
    ApprovalRepository,
    EventRepository,
    JobRepository,
    RunRepository,
    TenantRepository,
    UsageLedger,
)

__all__ = [
    "ApiKeyRepository",
    "ApprovalRepository",
    "Database",
    "EventRepository",
    "JobRepository",
    "RunRepository",
    "TenantRepository",
    "UsageLedger",
    "get_database",
    "reset_database",
]
