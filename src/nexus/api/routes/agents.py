"""Agent workflow endpoints: run, inspect, schedule and introspect the graph."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from nexus.api.deps import (
    CurrentPrincipal,
    RuntimeDep,
    enforce_quota,
    get_runtime,
    require_scope,
)
from nexus.observability import get_logger
from nexus.persistence.repositories import JobRepository, RunRepository
from nexus.schemas.agent import AgentRunRequest, AgentRunResponse
from nexus.schemas.tenancy import Principal

log = get_logger(__name__)

router = APIRouter(prefix="/v1/agents", tags=["agents"])

RunScope = Annotated[Principal, Depends(require_scope("agents:run"))]
QuotaChecked = Annotated[Principal, Depends(enforce_quota)]


@router.post("/run", response_model=AgentRunResponse, summary="Run the multi-agent workflow")
def run_agent(
    request: AgentRunRequest,
    principal: RunScope,
    _quota: QuotaChecked,
    runtime: RuntimeDep,
) -> AgentRunResponse:
    """Execute the LangGraph workflow synchronously.

    Returns ``status="awaiting_approval"`` with a ``pending_approval`` record
    when the agent proposes a high-risk action; the run resumes via
    ``POST /v1/approvals/{approval_id}/decision``.
    """
    return runtime.run(request, principal=principal)


@router.post(
    "/run-async",
    status_code=202,
    summary="Queue the workflow for background execution",
)
def run_agent_async(
    request: AgentRunRequest,
    principal: RunScope,
    background: BackgroundTasks,
    runtime: RuntimeDep,
) -> dict[str, Any]:
    """Queue a run and return a job handle immediately.

    This is the shape a scheduled or webhook-triggered workflow takes: the job
    row is the durable record, so a caller can poll ``GET /v1/agents/jobs/{id}``
    for the outcome. ``BackgroundTasks`` is the local stand-in for a worker
    queue -- the job state machine is identical either way.
    """
    jobs = JobRepository(runtime.deps.db)
    job_id = jobs.create(
        tenant_id=principal.tenant_id,
        kind="agent_run",
        payload=request.model_dump(mode="json"),
    )

    def execute() -> None:
        repo = JobRepository(get_runtime().deps.db)
        repo.mark_running(job_id)
        try:
            response = get_runtime().run(request, principal=principal)
            repo.mark_done(job_id, response.model_dump(mode="json"))
            log.info("job.completed", job_id=job_id, status=response.status)
        except Exception as exc:
            repo.mark_failed(job_id, f"{type(exc).__name__}: {exc}")
            log.error("job.failed", job_id=job_id, error=str(exc)[:300])

    background.add_task(execute)
    return {
        "job_id": job_id,
        "status": "queued",
        "poll": f"/v1/agents/jobs/{job_id}",
    }


@router.get("/jobs/{job_id}", summary="Poll a background run")
def get_job(job_id: str, principal: CurrentPrincipal, runtime: RuntimeDep) -> dict[str, Any]:
    job = JobRepository(runtime.deps.db).get(job_id, principal.tenant_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No job '{job_id}' for this tenant")
    return job


@router.get("/jobs", summary="List background runs")
def list_jobs(
    principal: CurrentPrincipal,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    jobs = JobRepository(runtime.deps.db).list_for_tenant(principal.tenant_id, limit=limit)
    return {"count": len(jobs), "jobs": jobs}


@router.get("/runs", summary="List run history")
def list_runs(
    principal: CurrentPrincipal,
    runtime: RuntimeDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 25,
) -> dict[str, Any]:
    runs = RunRepository(runtime.deps.db).list_for_tenant(principal.tenant_id, limit=limit)
    return {"count": len(runs), "runs": runs}


@router.get("/runs/{run_id}", summary="Fetch a completed run")
def get_run(run_id: str, principal: CurrentPrincipal, runtime: RuntimeDep) -> dict[str, Any]:
    run = RunRepository(runtime.deps.db).get(run_id, principal.tenant_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No run '{run_id}' for this tenant")
    return run


@router.get("/threads/{thread_id}", summary="Inspect checkpointed thread state")
def get_thread(
    thread_id: str, principal: CurrentPrincipal, runtime: RuntimeDep
) -> dict[str, Any]:
    """Current LangGraph checkpoint for a thread, including interrupt status."""
    return runtime.thread_state(thread_id, principal)


@router.get("/graph", summary="Workflow topology")
def describe_graph(runtime: RuntimeDep) -> dict[str, Any]:
    """Nodes, edges and checkpointer configuration of the compiled workflow."""
    return runtime.workflow.describe()
