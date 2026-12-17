"""API route modules, one per bounded capability."""

from nexus.api.routes import admin, agents, approvals, gateway, health, rag, tools, webhooks

__all__ = [
    "admin",
    "agents",
    "approvals",
    "gateway",
    "health",
    "rag",
    "tools",
    "webhooks",
]
