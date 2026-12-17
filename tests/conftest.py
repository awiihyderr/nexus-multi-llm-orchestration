"""Shared pytest fixtures.

Isolation strategy
------------------
Environment variables are set **at module import time**, before anything from
``nexus`` is imported. ``nexus.config`` loads ``.env`` with ``override=False``,
so values already present in the environment win -- which is what lets the
suite redirect the database, the checkpointer and the response cache into a
temporary directory and pin ``MOCK_LLM=true``.

The consequence that matters: **the whole suite runs offline at $0.00 and never
touches the developer's real ledger, cache or checkpoints.** The only tests that
can spend money are marked ``live`` and skipped unless ``--run-live`` is passed.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator

import pytest

# --- Environment isolation (must precede every `nexus` import) --------------

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="nexus-tests-"))

os.environ["MOCK_LLM"] = "true"
os.environ["LLM_CACHE_ENABLED"] = "false"
os.environ["NEXUS_DB_PATH"] = str(_TMP_ROOT / "nexus.sqlite")
os.environ["CHECKPOINT_DB_PATH"] = str(_TMP_ROOT / "checkpoints.sqlite")
os.environ["LLM_CACHE_PATH"] = str(_TMP_ROOT / "llm_cache.json")
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["GLOBAL_BUDGET_USD"] = "1.00"
os.environ["MAX_COST_PER_REQUEST_USD"] = "0.01"
os.environ["DEFAULT_TENANT_BUDGET_USD"] = "0.25"
os.environ["MAX_OUTPUT_TOKENS_HARD_CAP"] = "512"
os.environ["HITL_RISK_THRESHOLD"] = "high"

from nexus.config import PROJECT_ROOT, reload_settings
from nexus.persistence.db import Database, reset_database
from nexus.rag.retriever import HybridRetriever
from nexus.schemas.tenancy import Principal
from nexus.tenancy.seed import DEMO_API_KEYS, seed_tenancy
from nexus.tenancy.service import TenancyService

CORPUS_DIR = PROJECT_ROOT / "data" / "sample_docs"


# --- CLI options ------------------------------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run tests that make real, billable OpenRouter calls",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip ``live``-marked tests unless explicitly opted into."""
    if config.getoption("--run-live"):
        return
    skip = pytest.mark.skip(reason="needs --run-live (makes billable API calls)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


# --- Session fixtures -------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _cleanup_tmp() -> Iterator[None]:
    yield
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)


@pytest.fixture(scope="session")
def settings() -> Any:
    return reload_settings()


@pytest.fixture(scope="session")
def db(settings: Any) -> Iterator[Database]:
    """Seeded, temporary database shared by the session."""
    database = reset_database(settings.resolve_path(settings.nexus_db_path))
    database.wipe()
    seed_tenancy(database)
    yield database
    database.close()


@pytest.fixture(autouse=True)
def _clean_tables(db: Database) -> Iterator[None]:
    """Clear transactional tables between tests; keep tenants and keys."""
    db.truncate_all()
    yield


@pytest.fixture(scope="session")
def retriever(settings: Any) -> HybridRetriever:
    """Corpus indexed once -- ingestion is the slow part, and it is read-only."""
    instance = HybridRetriever(settings=settings)
    instance.ingest_directory(CORPUS_DIR)
    return instance


@pytest.fixture
def tenancy(db: Database) -> TenancyService:
    return TenancyService(db)


# --- Principals -------------------------------------------------------------

KEY_LEAD = "nexus-demo-acme-lead"
KEY_ENGINEER = "nexus-demo-acme-engineer"
KEY_CONTRACTOR = "nexus-demo-acme-contractor"
KEY_GLOBEX = "nexus-demo-globex-permit"
KEY_ADMIN = "nexus-demo-admin"


@pytest.fixture
def lead(tenancy: TenancyService) -> Principal:
    return tenancy.authenticate(KEY_LEAD)


@pytest.fixture
def engineer(tenancy: TenancyService) -> Principal:
    return tenancy.authenticate(KEY_ENGINEER)


@pytest.fixture
def contractor(tenancy: TenancyService) -> Principal:
    return tenancy.authenticate(KEY_CONTRACTOR)


@pytest.fixture
def globex(tenancy: TenancyService) -> Principal:
    return tenancy.authenticate(KEY_GLOBEX)


@pytest.fixture
def demo_keys() -> dict[str, dict[str, Any]]:
    return DEMO_API_KEYS


# --- Gateway / agent fixtures ----------------------------------------------


@pytest.fixture
def gateway(db: Database, settings: Any) -> Any:
    """Model gateway with the response cache disabled (mock mode only)."""
    from nexus.gateway.cache import ResponseCache
    from nexus.gateway.service import ModelGateway

    return ModelGateway(
        settings=settings,
        db=db,
        cache=ResponseCache(_TMP_ROOT / "unused.json", enabled=False),
    )


@pytest.fixture
def orchestrator(gateway: Any) -> Any:
    from nexus.gateway.orchestrator import MultiModelOrchestrator

    return MultiModelOrchestrator(gateway)


@pytest.fixture
def tool_client(retriever: HybridRetriever) -> Any:
    from nexus.connectors.sharepoint_mock import SharePointMockConnector
    from nexus.mcp_layer.client import ToolClient

    return ToolClient(
        services={"retriever": retriever, "connector": SharePointMockConnector(CORPUS_DIR)}
    )


@pytest.fixture
def agent_deps(
    db: Database, settings: Any, gateway: Any, retriever: HybridRetriever, tool_client: Any
) -> Any:
    """Dependency container wired entirely from test fixtures."""
    from nexus.agents.nodes.deps import AgentDeps

    deps = AgentDeps.build(
        settings=settings,
        db=db,
        gateway=gateway,
        retriever=retriever,
        tools=tool_client,
    )
    deps.services.update(tool_client.services)
    return deps


@pytest.fixture
def runtime(agent_deps: Any, tmp_path: Path) -> Any:
    """Agent runtime on a per-test checkpointer, so threads never leak."""
    from nexus.agents.graph import CompiledWorkflow
    from nexus.agents.runtime import AgentRuntime

    workflow = CompiledWorkflow(agent_deps, checkpoint_path=tmp_path / "checkpoints.sqlite")
    return AgentRuntime(workflow=workflow)


# --- API fixture ------------------------------------------------------------


@pytest.fixture
def api_client(db: Database, retriever: HybridRetriever) -> Iterator[Any]:
    """TestClient against the real app, with cached singletons reset."""
    from fastapi.testclient import TestClient

    from nexus.api import deps as api_deps
    from nexus.api.app import create_app

    api_deps.reset_dependencies()
    with TestClient(create_app()) as client:
        yield client
    api_deps.reset_dependencies()


@pytest.fixture
def auth() -> dict[str, str]:
    """Default auth header (engineering lead)."""
    return {"X-API-Key": KEY_LEAD}
