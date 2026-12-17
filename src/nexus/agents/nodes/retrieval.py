"""Retrieval node: ACL-scoped hybrid search for the current plan step.

The node always retrieves for the user's own question, and retrieves for the
active plan step's focus *in addition* -- never instead. That ordering matters:
a weak planner emits generic step descriptions, and folding them into a single
query drags retrieval away from what the caller actually asked. The two result
sets are merged under run-stable citation markers.

Permissions come from the principal reconstructed out of state, never from the
step or the query, so a plan cannot widen its own visibility.

Retrieved evidence lands in state in two forms: numbered ``citations`` (what the
answer will reference) and a ``retrieval`` summary carrying the ACL-filter count
and per-retriever scores, which is what makes "the permission filter actually
ran" observable rather than assumed.
"""

from __future__ import annotations

from typing import Any

from nexus.agents.nodes.deps import AgentDeps, current_plan_step, principal_from_state
from nexus.agents.state import AgentState
from nexus.errors import RetrievalError
from nexus.observability import get_logger, span
from nexus.rag.retriever import AccessContext

log = get_logger(__name__)


class RetrievalNodes:
    """Hybrid retrieval bound to a dependency container."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    def retrieve(self, state: AgentState) -> dict[str, Any]:
        """Run hybrid retrieval and record citations plus ACL telemetry."""
        with span("node.retrieve"):
            principal = principal_from_state(state)
            access = AccessContext.from_principal(principal)
            step = current_plan_step(state) or {}
            query = state.get("query", "")
            focus = self._step_focus(state, step)
            domain = self._resolve_domain(state)

            try:
                result = self.deps.retriever.retrieve(
                    query, access=access, domain=domain
                )
            except RetrievalError as exc:
                log.error("agent.retrieval_failed", run_id=state.get("run_id"), error=exc.message)
                return {
                    "retrieval": {"query": query, "hits": 0, "error": exc.message},
                    "citations": [],
                    "errors": [f"retrieval failed: {exc.message}"],
                }

            # A domain filter that eliminates everything is worse than no filter:
            # retry unfiltered rather than answering from an empty evidence set.
            if domain and not result.hits:
                log.info(
                    "agent.retrieval_domain_widened",
                    run_id=state.get("run_id"),
                    domain=domain,
                )
                result = self.deps.retriever.retrieve(query, access=access, domain=None)

            # Retrieve for the step's own focus *in addition to* the question,
            # never instead of it. A weak planner writes generic step
            # descriptions ("Collect and validate all required documentation"),
            # and folding those into one query drags retrieval away from what the
            # caller actually asked -- observed live, where a three-step plan
            # returned wind-load and rate-card evidence for a question about
            # lateral systems. Two local retrievals cost about 2 ms.
            fresh = [c.model_dump(mode="json") for c in result.citations()]
            for label, secondary_query, secondary_domain in (
                ("step_focus", focus, domain),
                ("domain_focus", query, self._domain_focus(state)),
            ):
                if not secondary_query or (label == "domain_focus" and not secondary_domain):
                    continue
                try:
                    secondary = self.deps.retriever.retrieve(
                        secondary_query, access=access, domain=secondary_domain
                    )
                    fresh += [c.model_dump(mode="json") for c in secondary.citations()]
                except RetrievalError as exc:  # the primary result still stands
                    log.warning("agent.secondary_retrieval_failed", pass_=label, error=exc.message)

            citations = self._merge_citations(state.get("citations") or [], fresh)
            summary = {
                "query": query,
                "step_focus_query": focus or None,
                "domain_filter": domain or "none",
                "domain_focus_pass": self._domain_focus(state) or "none",
                "hits": len(result.hits),
                "visible_chunks": result.total_candidates,
                "acl_filtered_chunks": result.acl_filtered_count,
                "dense_weight": result.dense_weight,
                "latency_ms": result.latency_ms,
                "documents": sorted({h.document.doc_id for h in result.hits}),
                "retriever_breakdown": [
                    {
                        "chunk_id": hit.chunk.chunk_id,
                        "doc_id": hit.document.doc_id,
                        "fused": hit.fused_score,
                        "dense": hit.dense_score,
                        "bm25": hit.lexical_score,
                        "dense_rank": hit.dense_rank,
                        "bm25_rank": hit.lexical_rank,
                        "retrievers": hit.retrievers,
                    }
                    for hit in result.hits
                ],
            }

            log.info(
                "agent.retrieved",
                run_id=state.get("run_id"),
                hits=len(result.hits),
                documents=summary["documents"],
                acl_filtered=result.acl_filtered_count,
            )
            return {"retrieval": summary, "citations": citations}

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _merge_citations(
        existing: list[dict[str, Any]], fresh: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Merge newly retrieved citations into the run's stable numbering.

        Each plan step retrieves for its own focus, and the retriever numbers
        its own results from ``[1]``. Replacing the citation list per step made
        markers written during step 1 resolve to step 3's documents -- the
        answer looked cited but the references were wrong.

        Merging by ``chunk_id`` keeps every marker stable for the whole run:
        evidence already seen keeps its number, and new evidence is appended
        with the next free one.
        """
        merged = [dict(c) for c in existing]
        by_chunk = {c.get("chunk_id"): c for c in merged}
        next_marker = max(
            (int(str(c.get("marker", "[0]")).strip("[]") or 0) for c in merged),
            default=0,
        )
        for citation in fresh:
            chunk_id = citation.get("chunk_id")
            if chunk_id in by_chunk:
                continue  # already numbered earlier in this run
            next_marker += 1
            entry = dict(citation)
            entry["marker"] = f"[{next_marker}]"
            merged.append(entry)
            by_chunk[chunk_id] = entry
        return merged

    @staticmethod
    def _step_focus(state: AgentState, step: dict[str, Any]) -> str:
        """The active step's own retrieval focus, or ``""`` if it adds nothing.

        Returns the step description only when it is distinct from the user's
        question. It is used as a *secondary* query, never as a replacement.
        """
        query = state.get("query", "")
        description = str(step.get("description") or "").strip()
        if not description or description.lower() in query.lower():
            return ""
        return description

    @staticmethod
    def _resolve_domain(state: AgentState) -> str | None:
        """Hard domain filter -- only ever from the *caller's* explicit hint.

        A model-inferred domain must never gate retrieval. Observed live: the
        planner classified "what lateral system and drift limit apply to a 24 m
        building?" as ``engineering`` (defensible), and the filter then excluded
        ``ARCH-001`` -- the architecture-domain document that actually holds the
        answer. The run returned wind-load and rate-card evidence instead, and
        the grounding score collapsed.

        The caller's ``domain_hint`` is a user instruction and is honoured. The
        planner's ``domain`` is a hint, used in :meth:`_domain_focus` to *add*
        in-domain evidence, never to remove anything.
        """
        hint = state.get("domain_hint")
        if not hint or hint == "general":
            return None
        return str(hint)

    @staticmethod
    def _domain_focus(state: AgentState) -> str | None:
        """The planner's inferred domain, used only as an additive retrieval pass."""
        inferred = state.get("domain")
        if not inferred or inferred == "general":
            return None
        if inferred == state.get("domain_hint"):
            return None  # already covered by the hard filter
        return str(inferred)
