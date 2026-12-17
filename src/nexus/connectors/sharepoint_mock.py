"""SharePoint-shaped mock connector over the local sample corpus.

Implements :class:`~nexus.connectors.base.DocumentConnector` with the semantics a
real SharePoint document library actually has, because those semantics are what
make the rest of the system correct:

* **Tenant scoping is enforced on read.** Asking for another tenant's document
  raises :class:`PermissionDeniedError`, not "not found with a hint" -- and not
  a silent empty result, which is how cross-tenant bugs hide.
* **Versions are immutable and additive.** A write bumps the minor version,
  retains the prior one in history, and returns a receipt. There is no delete.
* **Permissions come from the library, not the caller.** ``get_permissions``
  reads the document's own ACL; the caller cannot influence it.

Writes are held in memory and never touch the files on disk, so the sample
corpus stays pristine across runs while SOP-update workflows remain fully
demonstrable end to end.
"""

from __future__ import annotations

import hashlib
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nexus.config import get_settings
from nexus.connectors.base import ConnectorDocument, DocumentVersion, WriteReceipt
from nexus.errors import PermissionDeniedError, RetrievalError
from nexus.observability import get_logger
from nexus.rag.corpus import LoadedDocument, load_corpus
from nexus.schemas.rag import DocumentACL, DocumentMeta

log = get_logger(__name__)

SOURCE_SYSTEM = "sharepoint_mock"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bump_minor(version: str) -> str:
    """``v3.1`` -> ``v3.2``; falls back to appending ``.1`` for odd formats."""
    raw = version.lstrip("vV")
    parts = raw.split(".")
    try:
        if len(parts) >= 2:
            major, minor = int(parts[0]), int(parts[1])
            return f"v{major}.{minor + 1}"
        return f"v{int(parts[0])}.1"
    except ValueError:
        return f"{version}.1"


class SharePointMockConnector:
    """In-memory SharePoint document library backed by the sample corpus."""

    source_system = SOURCE_SYSTEM

    def __init__(self, corpus_dir: str | Path | None = None) -> None:
        settings = get_settings()
        self.corpus_dir = Path(corpus_dir) if corpus_dir else settings.resolve_path(
            "data/sample_docs"
        )
        self._lock = threading.RLock()
        self._docs: dict[str, ConnectorDocument] = {}
        self.load()

    # --- Loading ------------------------------------------------------------
    def load(self) -> int:
        """(Re)load the library from disk, discarding in-memory writes."""
        documents: list[LoadedDocument] = load_corpus(self.corpus_dir)
        with self._lock:
            self._docs = {}
            for doc in documents:
                self._docs[doc.meta.doc_id] = ConnectorDocument(
                    meta=doc.meta,
                    body=doc.body,
                    versions=[
                        DocumentVersion(
                            version=doc.meta.version,
                            modified_at=doc.meta.last_modified or _now(),
                            modified_by=doc.meta.acl.owner or "document-control",
                            change_note="Initial load from document library.",
                            checksum=doc.meta.checksum,
                            is_current=True,
                        )
                    ],
                )
            count = len(self._docs)
        log.info("connector.loaded", source_system=self.source_system, documents=count)
        return count

    # --- Internals ----------------------------------------------------------
    def _get_scoped(self, tenant_id: str, doc_id: str) -> ConnectorDocument:
        """Fetch a document, enforcing the tenant boundary."""
        with self._lock:
            document = self._docs.get(doc_id)
        if document is None:
            raise RetrievalError(
                f"Document '{doc_id}' does not exist in {self.source_system}",
                doc_id=doc_id,
            )
        if document.meta.acl.tenant_id != tenant_id:
            # Deny rather than 404: the caller is asking across a hard boundary.
            log.warning(
                "connector.cross_tenant_denied",
                doc_id=doc_id,
                requested_tenant=tenant_id,
                owning_tenant=document.meta.acl.tenant_id,
            )
            raise PermissionDeniedError(
                f"Document '{doc_id}' does not belong to tenant '{tenant_id}'",
                doc_id=doc_id,
                tenant_id=tenant_id,
            )
        return document

    # --- DocumentConnector --------------------------------------------------
    def list_documents(
        self, *, tenant_id: str, domain: str | None = None
    ) -> list[DocumentMeta]:
        with self._lock:
            documents = list(self._docs.values())
        out = [
            d.meta
            for d in documents
            if d.meta.acl.tenant_id == tenant_id and (domain is None or d.meta.domain == domain)
        ]
        return sorted(out, key=lambda m: m.doc_id)

    def fetch_document(self, *, tenant_id: str, doc_id: str) -> ConnectorDocument:
        return self._get_scoped(tenant_id, doc_id)

    def list_versions(self, *, tenant_id: str, doc_id: str) -> list[DocumentVersion]:
        document = self._get_scoped(tenant_id, doc_id)
        return sorted(document.versions, key=lambda v: v.modified_at, reverse=True)

    def get_permissions(self, *, tenant_id: str, doc_id: str) -> DocumentACL:
        return self._get_scoped(tenant_id, doc_id).meta.acl

    def write_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        body: str,
        author: str,
        change_note: str = "",
    ) -> WriteReceipt:
        """Create a new version of a document (in memory only)."""
        document = self._get_scoped(tenant_id, doc_id)
        with self._lock:
            previous_version = document.meta.version
            new_version = _bump_minor(previous_version)
            checksum = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
            written_at = _now()

            for version in document.versions:
                if version.is_current:
                    document.versions[document.versions.index(version)] = DocumentVersion(
                        version=version.version,
                        modified_at=version.modified_at,
                        modified_by=version.modified_by,
                        change_note=version.change_note,
                        checksum=version.checksum,
                        is_current=False,
                    )
            document.versions.append(
                DocumentVersion(
                    version=new_version,
                    modified_at=written_at,
                    modified_by=author,
                    change_note=change_note or "Updated by NEXUS agent after human approval.",
                    checksum=checksum,
                    is_current=True,
                )
            )
            # DocumentMeta is frozen: replace it with an updated copy.
            document.meta = document.meta.model_copy(
                update={
                    "version": new_version,
                    "last_modified": written_at,
                    "checksum": checksum,
                }
            )
            document.body = body

        receipt = WriteReceipt(
            doc_id=doc_id,
            new_version=new_version,
            previous_version=previous_version,
            written_at=written_at,
            written_by=author,
            change_note=change_note,
            target_system=f"{self.source_system}{document.meta.source_path}",
            bytes_written=len(body.encode("utf-8")),
        )
        log.info(
            "connector.write",
            doc_id=doc_id,
            tenant_id=tenant_id,
            previous_version=previous_version,
            new_version=new_version,
            author=author,
        )
        return receipt

    def health(self) -> dict[str, Any]:
        with self._lock:
            documents = list(self._docs.values())
        by_tenant: dict[str, int] = {}
        for document in documents:
            tid = document.meta.acl.tenant_id
            by_tenant[tid] = by_tenant.get(tid, 0) + 1
        return {
            "source_system": self.source_system,
            "status": "ready" if documents else "empty",
            "mode": "mock (no external Microsoft 365 tenant is contacted)",
            "corpus_dir": str(self.corpus_dir),
            "documents": len(documents),
            "documents_by_tenant": by_tenant,
            "supports": {
                "list_documents": True,
                "fetch_document": True,
                "list_versions": True,
                "get_permissions": True,
                "write_document": True,
                "delete_document": False,
            },
        }
