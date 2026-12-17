"""FastAPI application factory.

Wires middleware, exception handlers, routers and the static demo UI. Two
details worth calling out:

* **Typed errors map to HTTP statuses in one place.** Every
  :class:`~nexus.errors.NexusError` carries a ``code`` and an ``http_status``,
  so the handler below is the single translation point and every error response
  has the same envelope. Nothing in the business logic imports ``HTTPException``
  to signal a domain failure.
* **Startup is eager.** The lifespan hook builds the dependency graph, compiles
  the LangGraph workflow and ingests the corpus *before* the server accepts
  traffic, so the first request is not 10x slower than the rest and
  ``/health/ready`` tells the truth immediately.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from nexus import __version__
from nexus.api.deps import bootstrap, get_runtime
from nexus.api.middleware import TracingMiddleware
from nexus.api.routes import admin, agents, approvals, gateway, health, rag, tools, webhooks
from nexus.config import PROJECT_ROOT, get_settings
from nexus.errors import NexusError
from nexus.observability import configure_logging, get_logger

log = get_logger(__name__)

WEB_DIR = PROJECT_ROOT / "web"

DESCRIPTION = """
**NEXUS** is an enterprise multi-LLM orchestration and agent runtime platform.

* **Multi-LLM gateway** over OpenRouter with task/cost/latency-aware routing,
  four execution patterns (independent, parallel, sequential, collaborative),
  per-tenant metering and hard budget guards.
* **LangGraph agent runtime** -- a stateful multi-agent graph (Planner,
  Routing Supervisor, four domain specialists, Reviewer/Validator) with SQLite
  checkpointing and a human-in-the-loop interrupt.
* **MCP tool plane** -- an official-SDK MCP server over JSON-RPC stdio exposing
  schema-validated, permission-checked enterprise tools.
* **Agentic RAG** -- BM25 + dense hybrid retrieval with reciprocal-rank fusion,
  pre-retrieval ACL filtering and strict citation grounding.
* **Multi-tenant foundation** -- tenant isolation, role/group ACLs, API-key
  auth, quotas and per-tenant cost ceilings.

Authenticate with the `X-API-Key` header. Fetch demo keys from
`GET /v1/admin/demo-keys`.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise everything expensive before serving traffic."""
    configure_logging()
    settings = get_settings()
    deps = bootstrap()
    runtime = get_runtime()
    log.info(
        "api.startup",
        version=__version__,
        mode="mock" if settings.mock_llm else "live",
        documents=len(deps.retriever.documents),
        chunks=deps.retriever.vector_store.count(),
        tools=len(deps.tools.tool_names()),
        graph_nodes=len(runtime.workflow.describe()["nodes"]),
        global_budget_usd=settings.global_budget_usd,
    )
    try:
        yield
    finally:
        deps.gateway.close()
        log.info("api.shutdown")


def create_app() -> FastAPI:
    """Build the ASGI application."""
    settings = get_settings()

    app = FastAPI(
        title="NEXUS - Enterprise Multi-LLM Orchestration Platform",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(TracingMiddleware)

    # --- Error handling -----------------------------------------------------
    @app.exception_handler(NexusError)
    async def nexus_error_handler(_request: Request, exc: NexusError) -> JSONResponse:
        """Single translation point from domain errors to HTTP responses."""
        log.warning("api.domain_error", code=exc.code, status=exc.http_status, message=exc.message)
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "request_validation_error",
                    "message": "Request body or parameters failed validation",
                    "details": {"violations": exc.errors()[:10]},
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        log.exception("api.unhandled_error", error_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred",
                    "details": {"type": type(exc).__name__},
                }
            },
        )

    # --- Routers ------------------------------------------------------------
    app.include_router(health.router)
    app.include_router(gateway.router)
    app.include_router(agents.router)
    app.include_router(approvals.router)
    app.include_router(rag.router)
    app.include_router(tools.router)
    app.include_router(admin.router)
    app.include_router(webhooks.router)

    # --- Demo UI ------------------------------------------------------------
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def demo_ui() -> Any:
            index = WEB_DIR / "index.html"
            if index.exists():
                return FileResponse(str(index))
            return JSONResponse({"service": "nexus", "docs": "/docs"})

    log.debug("api.created", routes=len(app.routes), mock_llm=settings.mock_llm)
    return app


app = create_app()


def main() -> None:
    """``python -m nexus.api.app`` -- run the development server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "nexus.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
