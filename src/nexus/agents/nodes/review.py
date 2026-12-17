"""Reviewer/Validator node: citation grounding plus multi-model cross-check.

Validation runs in two stages, cheapest first:

1. **Deterministic grounding check** (free, local, always runs). Computes
   citation coverage and faithfulness against the cited excerpts. If the answer
   is ungrounded, that is established without spending a token.

2. **Independent model cross-check** (runs when the answer carries claims).
   A *different* model from the one that drafted the answer judges faithfulness
   against the same evidence. Using a different provider family is the point:
   two instances of one model share failure modes, so they do not constitute a
   check on each other.

The two signals are combined conservatively -- the answer is approved only when
the deterministic check passes *and* the cross-checking model did not object.
A validator that defers to the model would make the grounding metric decorative.
"""

from __future__ import annotations

from typing import Any

from nexus.agents.nodes.deps import AgentDeps
from nexus.agents.nodes.planning import extract_json
from nexus.agents.state import AgentState, usage_from_response
from nexus.observability import get_logger, span
from nexus.prompting import VALIDATOR_SYSTEM, render_context
from nexus.rag.grounding import validate_grounding
from nexus.schemas.common import TaskType
from nexus.schemas.llm import ChatMessage, LLMRequest
from nexus.schemas.rag import Citation

log = get_logger(__name__)

#: Minimum citation coverage for an answer to be releasable.
MIN_COVERAGE = 0.8


class ReviewNodes:
    """Validator node bound to a dependency container."""

    def __init__(self, deps: AgentDeps) -> None:
        self.deps = deps

    def validator(self, state: AgentState) -> dict[str, Any]:
        """Validate grounding, then cross-check with an independent model."""
        with span("node.validator"):
            answer = self._best_answer(state)
            citations = self._all_citations(state)
            grounding = validate_grounding(answer, citations)

            drafted_by = {
                finding.get("model_used")
                for finding in state.get("findings", [])
                if finding.get("model_used")
            }

            cross_check: dict[str, Any] = {}
            usage_update = None
            if answer and grounding.citation_count:
                cross_check, response = self._cross_check(
                    state, answer, citations, exclude_models=drafted_by
                )
                if response is not None:
                    usage_update = usage_from_response(response)

            issues = list(grounding.uncited_claims[:3])
            if grounding.notes and not grounding.grounded:
                issues.insert(0, grounding.notes)
            model_issues = [str(i) for i in cross_check.get("issues", []) if i]
            issues.extend(model_issues)

            model_approved = bool(cross_check.get("approved", True))
            approved = (
                bool(answer)
                and grounding.grounded
                and grounding.coverage >= MIN_COVERAGE
                and model_approved
            )

            verdict = cross_check.get("verdict") or grounding.notes
            if not approved and not verdict:
                verdict = "Answer failed grounding validation."

            validation = {
                "approved": approved,
                "grounding": grounding.model_dump(mode="json"),
                "cross_check_models": sorted(
                    m for m in [cross_check.get("model")] if m
                ),
                "agreement_score": self._agreement(state),
                "issues": issues[:6],
                "verdict": verdict,
                "model_confidence": cross_check.get("confidence"),
            }

            log.info(
                "agent.validated",
                run_id=state.get("run_id"),
                approved=approved,
                coverage=grounding.coverage,
                faithfulness=grounding.faithfulness,
                cross_check_model=cross_check.get("model"),
                issues=len(issues),
            )

            update: dict[str, Any] = {"validation": validation, "answer": answer}
            if usage_update is not None:
                update["usage"] = usage_update
            if cross_check.get("routing"):
                update["routing_decisions"] = [
                    {"node": "validator", **cross_check["routing"]}
                ]
            return update

    # --- cross-check --------------------------------------------------------
    def _cross_check(
        self,
        state: AgentState,
        answer: str,
        citations: list[Citation],
        *,
        exclude_models: set[str],
    ) -> tuple[dict[str, Any], Any]:
        """Ask an independent model whether the answer is faithful."""
        context = render_context(
            [
                {
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "version": c.version,
                    "text": c.excerpt,
                }
                for c in citations
            ]
        )
        judge = self._pick_judge(state, exclude_models)
        request = LLMRequest(
            messages=[
                ChatMessage(role="system", content=VALIDATOR_SYSTEM),
                ChatMessage(
                    role="user",
                    content=(
                        f"Original question: {state.get('query', '')}\n\n"
                        f"{context}\n\nDraft answer:\n{answer}"
                    ),
                ),
            ],
            task_type=TaskType.VALIDATION,
            json_mode=True,
            require_free=bool(state.get("require_free")),
            max_output_tokens=state.get("max_output_tokens"),
            model_override=judge,
            # Keep the drafters out of the judge's *fallback chain* as well. A
            # rate-limited judge would otherwise fail over onto the model that
            # wrote the answer, and a model grading its own output is not a
            # cross-check. Observed live before this was added.
            exclude_models=sorted(exclude_models),
            purpose="validator",
        )
        try:
            response = self.deps.gateway.complete(
                request,
                tenant_id=state["tenant_id"],
                principal_id=state.get("principal_id"),
                run_id=state.get("run_id"),
            )
        except Exception as exc:
            log.warning("agent.cross_check_failed", error=str(exc)[:200])
            # Fail *open* on the model signal only: the deterministic grounding
            # check still gates release, so a judge outage cannot wave through
            # an ungrounded answer.
            return {"approved": True, "issues": [], "verdict": ""}, None

        if response.model_used in exclude_models:
            # Every independent judge was unavailable. Report that honestly
            # rather than presenting self-review as a cross-check.
            log.warning(
                "agent.cross_check_unavailable",
                drafters=sorted(exclude_models),
                fell_back_to=response.model_used,
            )
            return {"approved": True, "issues": [], "verdict": "", "model": None}, response

        parsed = extract_json(response.content)
        return (
            {
                "approved": bool(parsed.get("approved", True)),
                "confidence": parsed.get("confidence"),
                "issues": parsed.get("issues") or [],
                "verdict": str(parsed.get("verdict") or "")[:400],
                "model": response.model_used,
                "routing": response.routing.model_dump(mode="json"),
            },
            response,
        )

    def _pick_judge(self, state: AgentState, exclude_models: set[str]) -> str | None:
        """Choose a validator model from a different provider than the drafter.

        Also honours the model's measured reasoning floor: pinning a model via
        ``model_override`` bypasses the router's constraints, so a judge chosen
        here must be one that can actually emit content within the run's token
        budget. Returning ``None`` hands the choice back to the router.
        """
        from nexus.gateway import catalog

        drafter_providers = {
            spec.provider
            for spec in (catalog.get_model(m) for m in exclude_models)
            if spec is not None
        }
        require_free = bool(state.get("require_free"))
        budget = self.deps.settings.clamp_output_tokens(state.get("max_output_tokens"))

        for spec in catalog.list_models(free_only=require_free):
            if spec.model_id in exclude_models:
                continue
            if spec.provider in drafter_providers:
                continue
            if spec.min_viable_output_tokens > budget:
                continue
            if TaskType.VALIDATION in spec.strengths:
                return spec.model_id
        return None  # let the router decide

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _best_answer(state: AgentState) -> str:
        """The answer under review: the last finding, else the answer channel."""
        findings = state.get("findings") or []
        if findings:
            # Multi-step plans: concatenate distinct step answers in order.
            contents = [f.get("content", "").strip() for f in findings if f.get("content")]
            unique: list[str] = []
            for content in contents:
                if content not in unique:
                    unique.append(content)
            if unique:
                return "\n\n".join(unique)
        return state.get("answer", "")

    @staticmethod
    def _all_citations(state: AgentState) -> list[Citation]:
        """Every citation gathered during the run, de-duplicated by marker."""
        seen: dict[str, Citation] = {}
        for raw in state.get("citations", []):
            citation = Citation.model_validate(raw)
            seen.setdefault(citation.marker, citation)
        for finding in state.get("findings", []):
            for raw in finding.get("citations", []):
                citation = Citation.model_validate(raw)
                seen.setdefault(citation.marker, citation)
        return [seen[m] for m in sorted(seen, key=lambda x: int(x.strip("[]") or 0))]

    @staticmethod
    def _agreement(state: AgentState) -> float | None:
        scores = [
            f.get("agreement_score")
            for f in state.get("findings", [])
            if f.get("agreement_score") is not None
        ]
        if not scores:
            return None
        return round(sum(float(s) for s in scores) / len(scores), 4)

    # --- routing function ---------------------------------------------------
    @staticmethod
    def route_after_validation(state: AgentState) -> str:
        """Propose the action if one is pending, otherwise finalise.

        The validator runs only after the supervisor has exhausted the plan, so
        there is no "more steps" branch to take here.
        """
        if state.get("requires_action") and state.get("allow_actions", True):
            return "propose_action"
        return "finalize"
