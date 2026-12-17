"""Deterministic offline model provider.

This is not a stub that returns a fixed string. It is a small rule-based
simulator that reads the *actual* prompt -- the planner JSON contract, the
``<context>`` evidence block, the validator instructions -- and emits a
well-formed, grounded response for that role. Three properties follow:

* **Deterministic.** Same prompt, same model slug -> byte-identical output. The
  test suite and the eval harness can therefore assert on content, not just on
  "no exception raised".
* **Genuinely grounded.** Specialist answers are assembled from the evidence
  excerpts in the prompt and carry the matching ``[n]`` markers, so citation
  coverage and faithfulness metrics measure something real offline.
* **Model-differentiated.** Output varies by model slug (phrasing, ordering,
  confidence), which is what lets parallel and collaborative patterns produce a
  meaningful agreement score instead of a trivial 1.0.

Cost is always ``$0.00`` billable; the shadow cost is still computed from the
catalog price card so offline runs remain cost-aware.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from nexus.prompting import ContextEntry, parse_context, parse_request
from nexus.schemas.llm import ChatMessage

# Deterministic per-model phrasing so parallel fan-outs differ in wording but
# agree on substance -- exactly the signal a cross-check validator looks for.
_OPENERS: tuple[str, ...] = (
    "Based on the retrieved documentation",
    "According to the governing documents",
    "The controlling references state",
    "Per the cited source material",
)
_HEDGES: tuple[str, ...] = (
    "This should be confirmed against the latest revision before issue.",
    "Verify currency of these references prior to submittal.",
    "Confirm applicability to the specific project jurisdiction.",
)


def _model_seed(model_id: str) -> int:
    """Stable small integer derived from the model slug."""
    return int(hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:8], 16)


def estimate_tokens(text: str) -> int:
    """Cheap, stable token estimate (~4 characters per token).

    Used for mock usage accounting *and* for the pre-flight budget guard, where
    a deterministic over-estimate is safer than an exact count obtained only
    after the call.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class MockProvider:
    """Rule-based offline completion provider."""

    def complete(
        self,
        *,
        model_id: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        purpose: str = "generic",
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """Produce a deterministic completion for ``messages``.

        Returns a provider-shaped dict (``content``, ``usage``,
        ``finish_reason``) so :class:`~nexus.gateway.service.ModelGateway` can
        treat mock, cache and live responses identically.
        """
        prompt = "\n".join(m.content for m in messages)
        system = next((m.content for m in messages if m.role == "system"), "")
        entries = parse_context(prompt)
        seed = _model_seed(model_id)

        content = self._dispatch(
            purpose=purpose,
            system=system,
            prompt=prompt,
            entries=entries,
            seed=seed,
            model_id=model_id,
            json_mode=json_mode,
        )
        content = self._clamp(content, max_output_tokens)

        prompt_tokens = estimate_tokens(prompt)
        completion_tokens = estimate_tokens(content)
        return {
            "content": content,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "finish_reason": "stop",
        }

    # --- Role dispatch ------------------------------------------------------
    def _dispatch(
        self,
        *,
        purpose: str,
        system: str,
        prompt: str,
        entries: list[ContextEntry],
        seed: int,
        model_id: str,
        json_mode: bool,
    ) -> str:
        if purpose == "planner" or "Planner agent" in system:
            return self._plan(prompt)
        if purpose == "supervisor" or "Routing Supervisor" in system:
            return self._route(prompt)
        if purpose == "cross_check_judge":
            # The collaborative adjudicator *synthesises a grounded answer* from
            # the candidates -- it does not emit a verdict. Routing it to the
            # verdict path would strip the citations out of the final answer.
            return self._specialist_answer(prompt, entries, seed, model_id)
        if purpose == "validator" or "Reviewer/Validator" in system:
            return self._validate(prompt, entries, seed)
        if purpose.startswith("specialist") or "Specialist" in system:
            return self._specialist_answer(prompt, entries, seed, model_id)
        if json_mode:
            return json.dumps({"ok": True, "model": model_id, "note": "mock response"})
        return self._specialist_answer(prompt, entries, seed, model_id)

    # --- Planner ------------------------------------------------------------
    @staticmethod
    def _plan(prompt: str) -> str:
        """Infer a plan from keyword signals in the question.

        The keyword table is the mock's stand-in for model judgement; it is
        also what the eval suite asserts routing/planning accuracy against.

        Only the delimited ``<request>`` region is scanned. Scanning the whole
        prompt would match the tool names the planner instructions enumerate
        (``submit_permit_application`` contains both "submit" and "permit"), so
        every request would look like a high-risk permitting action.
        """
        q = (parse_request(prompt) or prompt).lower()

        domain = "general"
        agent = "engineering_specialist"
        if any(k in q for k in ("permit", "zoning", "jurisdiction", "submittal", "code lookup")):
            domain, agent = "permitting", "permitting_specialist"
        elif any(k in q for k in ("sop", "procedure", "workflow", "qa step", "checklist")):
            domain, agent = "sop", "sop_specialist"
        elif any(k in q for k in ("facade", "egress", "layout", "architect", "spatial", "massing")):
            domain, agent = "architecture", "architecture_specialist"
        elif any(k in q for k in ("load", "structural", "beam", "seismic", "hvac", "mep", "duct")):
            domain, agent = "engineering", "engineering_specialist"

        action_keywords = {
            "submit": "submit_permit_application",
            "file the permit": "submit_permit_application",
            "update the sop": "update_sop",
            "publish": "publish_document",
            "approve": "approve_change_order",
            "issue": "issue_document",
        }
        action_type = ""
        for needle, action in action_keywords.items():
            if needle in q:
                action_type = action
                break
        requires_action = bool(action_type)
        risk = "high" if requires_action else ("medium" if domain == "permitting" else "low")

        tool_calls: list[str] = []
        if domain == "permitting":
            tool_calls.append("lookup_building_code")
        if any(k in q for k in ("cost", "budget", "schedule", "duration", "estimate")):
            tool_calls.append("estimate_cost_schedule")

        steps: list[dict[str, Any]] = [
            {
                "description": "Retrieve and analyse the governing documents for the request.",
                "assigned_agent": agent,
                "task_type": "reasoning",
                "requires_retrieval": True,
                "tool_calls": tool_calls,
            }
        ]
        if requires_action:
            steps.append(
                {
                    "description": (
                        f"Prepare the {action_type.replace('_', ' ')} payload for human review."
                    ),
                    "assigned_agent": agent,
                    "task_type": "drafting",
                    "requires_retrieval": False,
                    "tool_calls": [],
                }
            )

        return json.dumps(
            {
                "intent": "analyse_and_respond" if not requires_action else action_type,
                "domain": domain,
                "risk": risk,
                "requires_action": requires_action,
                "action_type": action_type,
                "steps": steps,
            }
        )

    @staticmethod
    def _route(prompt: str) -> str:
        q = prompt.lower()
        if "permit" in q or "zoning" in q:
            agent, tools = "permitting_specialist", ["lookup_building_code"]
        elif "sop" in q or "procedure" in q:
            agent, tools = "sop_specialist", []
        elif "load" in q or "structural" in q:
            agent, tools = "engineering_specialist", []
        else:
            agent, tools = "architecture_specialist", []
        return json.dumps(
            {
                "assigned_agent": agent,
                "tool_calls": tools,
                "reason": f"Keyword signals in the step map to the {agent}.",
            }
        )

    # --- Specialist ---------------------------------------------------------
    @staticmethod
    def _specialist_answer(
        prompt: str, entries: list[ContextEntry], seed: int, model_id: str
    ) -> str:
        if not entries:
            return (
                "I could not answer this from the available evidence. No documents "
                "matched the query under the caller's permissions, so there is no "
                "grounded basis for a response. Escalate to a document owner or "
                "broaden the retrieval scope."
            )

        opener = _OPENERS[seed % len(_OPENERS)]
        hedge = _HEDGES[seed % len(_HEDGES)]

        # Model-dependent evidence ordering: different models emphasise
        # different sources, which is what makes the agreement score non-trivial.
        ordered = list(entries)
        if seed % 2 == 1 and len(ordered) > 1:
            ordered = [ordered[1], ordered[0], *ordered[2:]]

        claims: list[str] = []
        for entry in ordered[:4]:
            sentence = entry.first_sentence()
            if not sentence:
                continue
            if not sentence.endswith((".", ";", ":")):
                sentence += "."
            claims.append(f"{sentence.rstrip('.;:')} [{entry.marker}].")

        if not claims:
            return "The retrieved evidence contained no usable text for this question."

        body = " ".join(claims)
        return f"{opener}: {body} {hedge}"

    # --- Validator ----------------------------------------------------------
    @staticmethod
    def _validate(prompt: str, entries: list[ContextEntry], seed: int) -> str:
        """Approve when the draft is cited and consistent with the evidence."""
        draft_section = prompt.rsplit("Draft answer:", maxsplit=1)[-1]
        has_citation = "[" in draft_section and "]" in draft_section
        refused = "could not answer this from the available evidence" in draft_section
        issues: list[str] = []

        if not entries:
            issues.append("No evidence was supplied to validate against.")
        if not has_citation and not refused:
            issues.append("Draft contains factual claims without citation markers.")

        approved = not issues or refused
        confidence = 0.92 if approved and has_citation else (0.7 if approved else 0.35)
        verdict = (
            "Draft is faithful to the supplied evidence and every claim is cited."
            if approved and has_citation
            else (
                "Draft correctly declines to answer unsupported by evidence."
                if refused
                else "Draft requires revision before release."
            )
        )
        return json.dumps(
            {
                "approved": approved,
                "confidence": confidence,
                "issues": issues,
                "verdict": verdict,
            }
        )

    # --- Helpers ------------------------------------------------------------
    @staticmethod
    def _clamp(content: str, max_output_tokens: int) -> str:
        """Honour the token ceiling so mock and live responses behave alike."""
        max_chars = max_output_tokens * 4
        if len(content) <= max_chars:
            return content
        return content[:max_chars].rstrip()


MOCK_PROVIDER = MockProvider()
"""Shared stateless mock provider instance."""
