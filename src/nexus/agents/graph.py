"""LangGraph workflow assembly.

Topology::

    START
      │
      v
    intake ──> planner ──> supervisor <───────────────┐
                               │                     │
                 ┌─────────────┼─────────────┬───────────────┐
                 v             v             v               │
             retrieve       tools      specialist ───────────┘
                 │             │        (plan cursor++)
                 └──────┬──────┘
                        v
                   supervisor
                        │ (plan exhausted)
                        v
                    validator
                        │
            ┌───────────┴────────────┐
            v                        v
     propose_action              finalize ──> END
            │                        ^
     ┌──────┴────────┐               │
     v               v               │
approval_gate   execute_action ──────┘
     │  (interrupt)  ^
     └───────────────┘ (approve / edit)
     └──────────────────> finalize   (reject)

Four properties of this shape are deliberate:

* **The supervisor is a hub, not a chain.** Retrieval, tools and specialists all
  return to it, so adding a capability means adding one edge pair rather than
  rewiring a pipeline.
* **Validation runs once, after the plan is exhausted.** Earlier drafts
  validated after every step, which cost an extra cross-check call per step for
  no additional signal.
* **Proposal is separate from interruption.** ``propose_action`` performs the
  side-effect-free preparation; ``approval_gate`` contains nothing but the
  ``interrupt()``, so resuming cannot duplicate an approval record.
* **Every path terminates at ``finalize``**, so there is exactly one place that
  decides terminal status and emits the completion event.

State is persisted by a SQLite checkpointer keyed on ``thread_id``, which is
what makes the ``approval_gate`` interrupt survive process exit.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from nexus.agents.nodes.deps import AgentDeps
from nexus.agents.nodes.execution import ExecutionNodes
from nexus.agents.nodes.hitl import HitlNodes
from nexus.agents.nodes.planning import PlanningNodes
from nexus.agents.nodes.retrieval import RetrievalNodes
from nexus.agents.nodes.review import ReviewNodes
from nexus.agents.state import AgentState
from nexus.observability import get_logger

log = get_logger(__name__)

WORKFLOW_NAME = "enterprise_agent"

NODE_NAMES = (
    "intake",
    "planner",
    "supervisor",
    "retrieve",
    "tools",
    "specialist",
    "validator",
    "propose_action",
    "approval_gate",
    "execute_action",
    "finalize",
)


def build_checkpointer(path: str | Path) -> SqliteSaver:
    """Create a SQLite checkpointer for thread/session persistence.

    ``check_same_thread=False`` is required because LangGraph executes nodes on
    worker threads while FastAPI serves requests on others; the saver guards its
    own writes. Swapping in ``PostgresSaver`` for a multi-process deployment is a
    one-line change here.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    return SqliteSaver(conn)


def build_graph(deps: AgentDeps) -> StateGraph:
    """Wire the uncompiled workflow graph against ``deps``."""
    planning = PlanningNodes(deps)
    retrieval = RetrievalNodes(deps)
    execution = ExecutionNodes(deps)
    review = ReviewNodes(deps)
    hitl = HitlNodes(deps)

    graph: StateGraph = StateGraph(AgentState)

    graph.add_node("intake", planning.intake)
    graph.add_node("planner", planning.planner)
    graph.add_node("supervisor", planning.supervisor)
    graph.add_node("retrieve", retrieval.retrieve)
    graph.add_node("tools", execution.tools)
    graph.add_node("specialist", execution.specialist)
    graph.add_node("validator", review.validator)
    graph.add_node("propose_action", hitl.propose_action)
    graph.add_node("approval_gate", hitl.approval_gate)
    graph.add_node("execute_action", hitl.execute_action)
    graph.add_node("finalize", hitl.finalize)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "planner")
    graph.add_edge("planner", "supervisor")

    # The supervisor dispatches; retrieval and tools loop back to it.
    graph.add_conditional_edges(
        "supervisor",
        PlanningNodes.route_from_supervisor,
        {
            "retrieve": "retrieve",
            "tools": "tools",
            "specialist": "specialist",
            "validator": "validator",
        },
    )
    graph.add_edge("retrieve", "supervisor")
    graph.add_edge("tools", "supervisor")
    # The specialist advances the plan cursor, so control returns to the
    # supervisor, which routes to the validator once the plan is exhausted.
    graph.add_edge("specialist", "supervisor")

    graph.add_conditional_edges(
        "validator",
        ReviewNodes.route_after_validation,
        {"propose_action": "propose_action", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "propose_action",
        HitlNodes.route_after_proposal,
        {"approval_gate": "approval_gate", "execute_action": "execute_action"},
    )
    graph.add_conditional_edges(
        "approval_gate",
        HitlNodes.route_after_approval,
        {"execute_action": "execute_action", "finalize": "finalize"},
    )
    graph.add_edge("execute_action", "finalize")
    graph.add_edge("finalize", END)

    return graph


class CompiledWorkflow:
    """A compiled graph plus the checkpointer that persists its threads."""

    def __init__(self, deps: AgentDeps, checkpoint_path: str | Path | None = None) -> None:
        self.deps = deps
        self.checkpoint_path = Path(
            checkpoint_path or deps.settings.resolve_path(deps.settings.checkpoint_db_path)
        )
        self.checkpointer = build_checkpointer(self.checkpoint_path)
        self.graph = build_graph(deps).compile(checkpointer=self.checkpointer)
        log.info(
            "workflow.compiled",
            workflow=WORKFLOW_NAME,
            nodes=len(NODE_NAMES),
            checkpointer=str(self.checkpoint_path),
        )

    def describe(self) -> dict[str, Any]:
        """Introspection payload for the ``/v1/agents/graph`` endpoint."""
        return {
            "workflow": WORKFLOW_NAME,
            "nodes": list(NODE_NAMES),
            "entry_point": "intake",
            "terminal_node": "finalize",
            "interrupt_node": "approval_gate",
            "checkpointer": {
                "backend": "sqlite",
                "path": str(self.checkpoint_path),
                "postgres_ready": True,
            },
            "edges": [
                {"from": "START", "to": "intake"},
                {"from": "intake", "to": "planner"},
                {"from": "planner", "to": "supervisor"},
                {
                    "from": "supervisor",
                    "to": ["retrieve", "tools", "specialist", "validator"],
                    "conditional": True,
                },
                {"from": "retrieve", "to": "supervisor"},
                {"from": "tools", "to": "supervisor"},
                {"from": "specialist", "to": "supervisor"},
                {
                    "from": "validator",
                    "to": ["propose_action", "finalize"],
                    "conditional": True,
                },
                {
                    "from": "propose_action",
                    "to": ["approval_gate", "execute_action"],
                    "conditional": True,
                },
                {
                    "from": "approval_gate",
                    "to": ["execute_action", "finalize"],
                    "conditional": True,
                },
                {"from": "execute_action", "to": "finalize"},
                {"from": "finalize", "to": "END"},
            ],
        }


_WORKFLOW: CompiledWorkflow | None = None
_LOCK = threading.Lock()


def get_workflow(deps: AgentDeps | None = None) -> CompiledWorkflow:
    """Process-wide compiled-workflow singleton.

    Compilation and corpus ingestion are the expensive parts of startup, so they
    happen once per process rather than per request.
    """
    global _WORKFLOW
    with _LOCK:
        if _WORKFLOW is None:
            _WORKFLOW = CompiledWorkflow(deps or AgentDeps.build())
        return _WORKFLOW


def reset_workflow() -> None:
    """Drop the singleton (test fixture support)."""
    global _WORKFLOW
    with _LOCK:
        _WORKFLOW = None
