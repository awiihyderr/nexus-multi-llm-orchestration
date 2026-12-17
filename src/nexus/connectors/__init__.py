"""Enterprise content connectors (interface + local mock implementations)."""

from nexus.connectors.base import (
    ConnectorDocument,
    DocumentConnector,
    DocumentVersion,
    WriteReceipt,
)
from nexus.connectors.m365_graph_mock import (
    M365GraphMockConnector,
    acl_from_role_assignments,
    role_assignments_from_acl,
)
from nexus.connectors.sharepoint_mock import SharePointMockConnector

__all__ = [
    "ConnectorDocument",
    "DocumentConnector",
    "DocumentVersion",
    "M365GraphMockConnector",
    "SharePointMockConnector",
    "WriteReceipt",
    "acl_from_role_assignments",
    "role_assignments_from_acl",
]
