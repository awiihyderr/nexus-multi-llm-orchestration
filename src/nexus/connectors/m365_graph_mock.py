"""Microsoft Graph-shaped facade over the SharePoint mock.

Where :mod:`nexus.connectors.sharepoint_mock` models a *document library*, this
module models the *API envelope* a real Microsoft 365 integration has to work
through. It exists to prove the boundary is designed for a live Graph
integration rather than retrofitted onto one:

* resources are addressed as ``sites/{siteId}/drive/items/{itemId}``;
* responses use Graph's ``value`` collection wrapper and ``@odata`` annotations;
* permissions come back as ``roleAssignments`` with ``grantedToV2`` identity
  sets, which is the shape that has to be mapped onto
  :class:`~nexus.schemas.rag.DocumentACL`;
* ``listVersions`` mirrors ``driveItem/versions``.

The mapping function :func:`acl_from_role_assignments` is the single place a live
Graph response would be translated, and it is unit-tested -- so the risky part of
a future integration is already pinned down.

Nothing here performs network I/O. Swapping in the real Graph means replacing
the private ``_*`` readers with authenticated ``httpx`` calls; every caller and
every schema above this layer stays unchanged.
"""

from __future__ import annotations

from typing import Any

from nexus.connectors.sharepoint_mock import SharePointMockConnector
from nexus.observability import get_logger
from nexus.schemas.rag import DocumentACL

log = get_logger(__name__)

GRAPH_VERSION = "v1.0"
GRAPH_BASE = f"https://graph.microsoft.com/{GRAPH_VERSION}"

#: tenant_id -> the Graph site that would host its document library.
SITE_MAP: dict[str, str] = {
    "acme-engineering": "acme.sharepoint.com,site-acme-eng,web-standards",
    "globex-construction": "globex.sharepoint.com,site-gx-permit,web-permitting",
}

#: ACL group -> the Entra ID (Azure AD) security group that would back it.
GROUP_TO_ENTRA_ID: dict[str, str] = {
    "eng-all": "11111111-1111-4111-8111-111111111111",
    "eng-structural": "22222222-2222-4222-8222-222222222222",
    "eng-leadership": "33333333-3333-4333-8333-333333333333",
    "sop-authors": "44444444-4444-4444-8444-444444444444",
    "gx-permitting": "55555555-5555-4555-8555-555555555555",
    "gx-field": "66666666-6666-4666-8666-666666666666",
}

#: SharePoint role definition -> the roles it implies in this system.
ROLE_DEFINITION_MAP: dict[str, tuple[str, ...]] = {
    "read": ("engineer", "contractor", "field_supervisor", "permitting_officer"),
    "write": ("eng-lead", "engineer", "permitting_officer"),
    "owner": ("eng-lead", "admin"),
}

#: Graph sensitivity label id -> our classification vocabulary.
SENSITIVITY_LABELS: dict[str, str] = {
    "public": "d0000000-0000-0000-0000-000000000001",
    "internal": "d0000000-0000-0000-0000-000000000002",
    "confidential": "d0000000-0000-0000-0000-000000000003",
    "restricted": "d0000000-0000-0000-0000-000000000004",
}
_LABEL_TO_CLASSIFICATION = {v: k for k, v in SENSITIVITY_LABELS.items()}


def acl_from_role_assignments(
    *,
    tenant_id: str,
    role_assignments: list[dict[str, Any]],
    sensitivity_label_id: str | None = None,
    owner: str = "",
) -> DocumentACL:
    """Map a Graph ``roleAssignments`` collection onto a :class:`DocumentACL`.

    This is the translation a live Microsoft 365 connector has to get right, so
    it is isolated here and covered by tests. Unknown role definitions and
    unknown sensitivity labels both fail *closed*: an unrecognised grant
    contributes no roles, and an unrecognised label becomes ``restricted``.

    Args:
        tenant_id: owning tenant for the resulting ACL.
        role_assignments: Graph-shaped grants, each with ``roleDefinition`` and
            ``grantedToV2.group.displayName``.
        sensitivity_label_id: Graph sensitivity label GUID, if present.
        owner: display name of the document owner.

    Returns:
        The equivalent :class:`DocumentACL`.
    """
    groups: list[str] = []
    roles: set[str] = set()

    for assignment in role_assignments:
        definition = str(assignment.get("roleDefinition", "")).lower()
        granted = assignment.get("grantedToV2") or {}
        group = (granted.get("group") or {}).get("displayName")
        if group and group not in groups:
            groups.append(str(group))
        roles.update(ROLE_DEFINITION_MAP.get(definition, ()))

    if sensitivity_label_id is None:
        classification = "internal"
    else:
        classification = _LABEL_TO_CLASSIFICATION.get(sensitivity_label_id, "restricted")

    return DocumentACL(
        tenant_id=tenant_id,
        allowed_groups=groups,
        allowed_roles=sorted(roles),
        classification=classification,  # type: ignore[arg-type]
        owner=owner,
    )


def role_assignments_from_acl(acl: DocumentACL) -> list[dict[str, Any]]:
    """Inverse mapping: render an ACL as a Graph ``roleAssignments`` collection."""
    return [
        {
            "roleDefinition": "owner" if "leadership" in group else "read",
            "grantedToV2": {
                "group": {
                    "id": GROUP_TO_ENTRA_ID.get(group, "00000000-0000-0000-0000-000000000000"),
                    "displayName": group,
                }
            },
        }
        for group in acl.allowed_groups
    ]


class M365GraphMockConnector:
    """Graph-shaped read/write facade over :class:`SharePointMockConnector`."""

    source_system = "m365_graph_mock"

    def __init__(self, inner: SharePointMockConnector | None = None) -> None:
        self.inner = inner or SharePointMockConnector()

    # --- Addressing ---------------------------------------------------------
    @staticmethod
    def site_id(tenant_id: str) -> str:
        return SITE_MAP.get(tenant_id, f"{tenant_id}.sharepoint.com,site-default,web-default")

    @staticmethod
    def item_id(doc_id: str) -> str:
        """Graph driveItem ids are opaque; derive a stable one from the doc id."""
        return f"01{doc_id.replace('-', '').upper()}ITEM"

    def _item_url(self, tenant_id: str, doc_id: str) -> str:
        return f"{GRAPH_BASE}/sites/{self.site_id(tenant_id)}/drive/items/{self.item_id(doc_id)}"

    # --- Graph-shaped reads -------------------------------------------------
    def list_drive_items(
        self, *, tenant_id: str, domain: str | None = None
    ) -> dict[str, Any]:
        """``GET /sites/{siteId}/drive/root/children`` equivalent."""
        documents = self.inner.list_documents(tenant_id=tenant_id, domain=domain)
        return {
            "@odata.context": f"{GRAPH_BASE}/$metadata#driveItems",
            "@odata.count": len(documents),
            "value": [
                {
                    "id": self.item_id(meta.doc_id),
                    "name": f"{meta.doc_id} {meta.title}.docx",
                    "webUrl": f"https://{self.site_id(tenant_id).split(',')[0]}{meta.source_path}",
                    "lastModifiedDateTime": meta.last_modified,
                    "size": None,
                    "file": {"mimeType": "application/vnd.openxmlformats-officedocument"},
                    "listItem": {
                        "fields": {
                            "DocumentId": meta.doc_id,
                            "Title": meta.title,
                            "Domain": meta.domain,
                            "DocumentVersion": meta.version,
                            "Classification": meta.acl.classification,
                        }
                    },
                    "sensitivityLabel": {
                        "id": SENSITIVITY_LABELS.get(meta.acl.classification),
                        "displayName": meta.acl.classification,
                    },
                }
                for meta in documents
            ],
        }

    def get_drive_item_content(self, *, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """``GET /sites/{siteId}/drive/items/{itemId}/content`` equivalent."""
        document = self.inner.fetch_document(tenant_id=tenant_id, doc_id=doc_id)
        return {
            "id": self.item_id(doc_id),
            "webUrl": self._item_url(tenant_id, doc_id),
            "documentId": doc_id,
            "title": document.meta.title,
            "version": document.meta.version,
            "contentType": "text/markdown",
            "content": document.body,
            "sensitivityLabel": {
                "id": SENSITIVITY_LABELS.get(document.meta.acl.classification),
                "displayName": document.meta.acl.classification,
            },
        }

    def list_item_versions(self, *, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """``GET /sites/{siteId}/drive/items/{itemId}/versions`` equivalent."""
        versions = self.inner.list_versions(tenant_id=tenant_id, doc_id=doc_id)
        return {
            "@odata.context": f"{GRAPH_BASE}/$metadata#driveItemVersions",
            "value": [
                {
                    "id": version.version,
                    "lastModifiedDateTime": version.modified_at,
                    "lastModifiedBy": {"user": {"displayName": version.modified_by}},
                    "publication": {
                        "level": "published" if version.is_current else "checkout",
                        "versionId": version.version,
                    },
                    "changeNote": version.change_note,
                }
                for version in versions
            ],
        }

    def list_item_permissions(self, *, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """``GET /sites/{siteId}/drive/items/{itemId}/permissions`` equivalent."""
        acl = self.inner.get_permissions(tenant_id=tenant_id, doc_id=doc_id)
        return {
            "@odata.context": f"{GRAPH_BASE}/$metadata#permissions",
            "value": role_assignments_from_acl(acl),
            "sensitivityLabel": {
                "id": SENSITIVITY_LABELS.get(acl.classification),
                "displayName": acl.classification,
            },
            "mappedAcl": acl.model_dump(mode="json"),
        }

    # --- Graph-shaped write -------------------------------------------------
    def upload_item_content(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        content: str,
        author: str,
        change_note: str = "",
    ) -> dict[str, Any]:
        """``PUT /sites/{siteId}/drive/items/{itemId}/content`` equivalent."""
        receipt = self.inner.write_document(
            tenant_id=tenant_id,
            doc_id=doc_id,
            body=content,
            author=author,
            change_note=change_note,
        )
        return {
            "id": self.item_id(doc_id),
            "webUrl": self._item_url(tenant_id, doc_id),
            "@nexus.receipt": receipt.to_dict(),
            "publication": {"level": "published", "versionId": receipt.new_version},
        }

    def health(self) -> dict[str, Any]:
        inner = self.inner.health()
        return {
            "source_system": self.source_system,
            "graph_version": GRAPH_VERSION,
            "status": inner["status"],
            "mode": (
                "mock Graph facade - no Microsoft 365 / SharePoint / Teams / Outlook "
                "tenant is contacted and no credentials are required"
            ),
            "sites": {tenant: self.site_id(tenant) for tenant in SITE_MAP},
            "entra_groups_mapped": len(GROUP_TO_ENTRA_ID),
            "inner_connector": inner,
        }
