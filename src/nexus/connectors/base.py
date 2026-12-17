"""Enterprise content connector interface.

The contract every document source must satisfy to participate in retrieval.
It is intentionally the *intersection* of what Microsoft Graph, SharePoint REST,
Google Drive and a plain filesystem can all provide, so the agent runtime never
depends on a vendor-specific capability:

* ``list_documents``  - enumerate items with metadata, scoped to a tenant
* ``fetch_document``  - retrieve one item's content at a given version
* ``list_versions``   - version history (ids, labels, timestamps, authors)
* ``get_permissions`` - the ACL as groups/roles/classification
* ``write_document``  - create a new version (the only mutating operation)

Three design rules are enforced by the interface rather than by convention:

1. **Tenant is a parameter, not a configuration.** Every read takes a
   ``tenant_id``, so a connector instance cannot accidentally serve the wrong
   customer's content.
2. **Permissions travel with content.** ``fetch_document`` returns the ACL
   alongside the body, so nothing downstream can index content without also
   having the rules that govern it.
3. **Writes are versioned, never destructive.** ``write_document`` creates a new
   version; there is deliberately no ``delete``.

No real Microsoft 365 / SharePoint tenant is contacted anywhere in this build --
:mod:`nexus.connectors.sharepoint_mock` implements the interface over the local
sample corpus, and :mod:`nexus.connectors.m365_graph_mock` wraps it in a
Graph-shaped envelope to show how a live connector would slot in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from nexus.schemas.rag import DocumentACL, DocumentMeta


@dataclass(frozen=True)
class DocumentVersion:
    """One entry in a document's version history."""

    version: str
    modified_at: str
    modified_by: str
    change_note: str = ""
    checksum: str = ""
    is_current: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "modified_at": self.modified_at,
            "modified_by": self.modified_by,
            "change_note": self.change_note,
            "checksum": self.checksum,
            "is_current": self.is_current,
        }


@dataclass
class ConnectorDocument:
    """A document as returned by a connector: metadata, ACL and body."""

    meta: DocumentMeta
    body: str
    versions: list[DocumentVersion] = field(default_factory=list)

    @property
    def acl(self) -> DocumentACL:
        return self.meta.acl


@dataclass(frozen=True)
class WriteReceipt:
    """Result of a versioned write."""

    doc_id: str
    new_version: str
    previous_version: str
    written_at: str
    written_by: str
    change_note: str
    target_system: str
    bytes_written: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "new_version": self.new_version,
            "previous_version": self.previous_version,
            "written_at": self.written_at,
            "written_by": self.written_by,
            "change_note": self.change_note,
            "target_system": self.target_system,
            "bytes_written": self.bytes_written,
        }


@runtime_checkable
class DocumentConnector(Protocol):
    """Interface implemented by every content source."""

    #: Stable identifier used as ``DocumentMeta.source_system``.
    source_system: str

    def list_documents(
        self, *, tenant_id: str, domain: str | None = None
    ) -> list[DocumentMeta]:
        """Enumerate documents available to ``tenant_id``."""
        ...

    def fetch_document(self, *, tenant_id: str, doc_id: str) -> ConnectorDocument:
        """Fetch one document's metadata, ACL and body."""
        ...

    def list_versions(self, *, tenant_id: str, doc_id: str) -> list[DocumentVersion]:
        """Version history for a document, newest first."""
        ...

    def get_permissions(self, *, tenant_id: str, doc_id: str) -> DocumentACL:
        """The ACL governing a document."""
        ...

    def write_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        body: str,
        author: str,
        change_note: str = "",
    ) -> WriteReceipt:
        """Create a new version of a document. Never destructive."""
        ...

    def health(self) -> dict[str, Any]:
        """Connector readiness and inventory summary."""
        ...
