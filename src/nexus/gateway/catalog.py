"""Model catalog: the routable universe of models and their price/capability cards.

Pricing is USD per 1M tokens as published by OpenRouter. The catalog is static
and version-controlled on purpose -- cost estimation must be reproducible and
auditable, so the system never infers a price from an untrusted response body.

**Every entry below was verified against the live ``GET /models`` endpoint**, and
``scripts/probe_models.py`` re-runs that reconciliation on demand, reporting
retired slugs and price drift. That probe is not decoration: the first time it
ran against this catalog it found six slugs that had been retired upstream and
two whose prices had moved, which is exactly the failure mode that makes a
hand-written price card dangerous without one.

Tiering
-------
``:free`` models are the default routing target for this build: they are
genuinely zero-cost, which is what keeps the whole portfolio demo inside a
fraction of a cent. The paid entries are deliberately the cheapest competent
models available, so a live demonstration of *non-zero* cost metering still
rounds to a few millionths of a dollar.

Provider diversity is a design requirement, not an accident: the parallel and
collaborative patterns need genuinely independent opinions, and a validator must
come from a different family than the drafter. Nine providers are represented.

Reasoning floors
----------------
Most of the current free tier are *reasoning* models: they stream a separate
chain-of-thought channel and return **empty answer content** if the completion
budget is exhausted before they finish thinking. ``min_viable_output_tokens``
records the smallest budget at which each model actually emitted content, and the
router treats it as a hard constraint. Those numbers are measured, not guessed --
the live probe that produced them is in ``docs/MODEL_VERIFICATION.md``.
"""

from __future__ import annotations

from nexus.schemas.common import LatencyClass, TaskType
from nexus.schemas.llm import ModelSpec

# --- Free tier (zero billable cost) -----------------------------------------

FREE_MODELS: list[ModelSpec] = [
    ModelSpec(
        model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
        label="Nemotron 3 Ultra 550B (free)",
        provider="nvidia",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=1_000_000,
        latency_class=LatencyClass.BATCH,
        quality=9,
        strengths=[TaskType.REASONING, TaskType.VALIDATION, TaskType.DRAFTING],
        is_free=True,
        emits_reasoning=True,
        min_viable_output_tokens=128,
        notes=(
            "Strongest free model; a 550B MoE, so it is slow -- reserved for BATCH "
            "work. Measured: emits answer content from a 128-token budget."
        ),
    ),
    ModelSpec(
        model_id="google/gemma-4-31b-it:free",
        label="Gemma 4 31B IT (free)",
        provider="google",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=262_144,
        latency_class=LatencyClass.STANDARD,
        quality=8,
        strengths=[TaskType.REASONING, TaskType.SUMMARIZATION, TaskType.DRAFTING],
        is_free=True,
        min_viable_output_tokens=128,
        notes=(
            "Strong free generalist, but heavily rate-limited (429) at the time of "
            "measurement -- kept in the catalog because the fallback chain handles it."
        ),
    ),
    ModelSpec(
        model_id="recursive/flint-v1.1:free",
        label="Flint v1.1 (free)",
        provider="recursive",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=262_144,
        latency_class=LatencyClass.STANDARD,
        quality=7,
        strengths=[TaskType.REASONING, TaskType.CODE, TaskType.VALIDATION],
        is_free=True,
        emits_reasoning=True,
        min_viable_output_tokens=512,
        notes=(
            "Independent family from Google/NVIDIA - the adversarial cross-checker. "
            "Measured: returns empty content below a 512-token budget."
        ),
    ),
    ModelSpec(
        model_id="google/gemma-4-26b-a4b-it:free",
        label="Gemma 4 26B-A4B IT (free)",
        provider="google",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=262_144,
        latency_class=LatencyClass.REALTIME,
        quality=7,
        strengths=[TaskType.SUMMARIZATION, TaskType.EXTRACTION, TaskType.VALIDATION],
        is_free=True,
        min_viable_output_tokens=128,
        notes=(
            "Sparse MoE with ~4B active parameters: near-realtime at 26B-class "
            "quality. Also rate-limited at the time of measurement."
        ),
    ),
    ModelSpec(
        model_id="nvidia/nemotron-3.5-lightning:free",
        label="Nemotron 3.5 Lightning (free)",
        provider="nvidia",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=1_000_000,
        latency_class=LatencyClass.REALTIME,
        quality=7,
        strengths=[
            TaskType.CLASSIFICATION,
            TaskType.EXTRACTION,
            TaskType.SUMMARIZATION,
        ],
        is_free=True,
        emits_reasoning=True,
        min_viable_output_tokens=1024,
        notes=(
            "Fast, long-context classifier -- but measured to emit NO content even at "
            "a 512-token budget, because reasoning consumes all of it. The router "
            "therefore excludes it under the default 512-token hard cap; it becomes "
            "eligible only if MAX_OUTPUT_TOKENS_HARD_CAP is deliberately raised."
        ),
    ),
    ModelSpec(
        model_id="liquid/lfm-3-1.7b:free",
        label="LFM 3 1.7B (free)",
        provider="liquid",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=262_144,
        latency_class=LatencyClass.REALTIME,
        quality=4,
        strengths=[TaskType.CLASSIFICATION],
        is_free=True,
        emits_reasoning=True,
        min_viable_output_tokens=512,
        notes=(
            "Tiny and very fast; last-resort free classifier. Measured: needs a "
            "512-token budget before it stops thinking and answers."
        ),
    ),
    ModelSpec(
        model_id="openrouter/free",
        label="OpenRouter auto-routed free tier",
        provider="openrouter",
        prompt_usd_per_mtok=0.0,
        completion_usd_per_mtok=0.0,
        context_window=200_000,
        latency_class=LatencyClass.STANDARD,
        quality=6,
        strengths=[TaskType.SUMMARIZATION],
        is_free=True,
        min_viable_output_tokens=128,
        notes=(
            "OpenRouter picks the serving model, so output is not reproducible across "
            "calls. Kept as an availability backstop, never as a primary target. "
            "Measured: answered within a 128-token budget."
        ),
    ),
]

# --- Ultra-low-cost paid tier ------------------------------------------------

LOW_COST_MODELS: list[ModelSpec] = [
    ModelSpec(
        model_id="upstage/solar-mini-4-5",
        label="Solar Mini 4.5",
        provider="upstage",
        prompt_usd_per_mtok=0.01,
        completion_usd_per_mtok=0.04,
        context_window=524_288,
        latency_class=LatencyClass.REALTIME,
        quality=6,
        strengths=[
            TaskType.CLASSIFICATION,
            TaskType.EXTRACTION,
            TaskType.SUMMARIZATION,
        ],
        notes="Cheapest paid model on the platform: ~$0.00001 for a 256-token answer.",
    ),
    ModelSpec(
        model_id="mistralai/mistral-nemo",
        label="Mistral Nemo 12B",
        provider="mistralai",
        prompt_usd_per_mtok=0.029,
        completion_usd_per_mtok=0.030,
        context_window=131_072,
        latency_class=LatencyClass.STANDARD,
        quality=7,
        strengths=[TaskType.DRAFTING, TaskType.SUMMARIZATION, TaskType.EXTRACTION],
        notes="Cheap long-context drafter; paid-tier smoke-test target.",
    ),
    ModelSpec(
        model_id="meta-llama/llama-3.1-8b-instruct",
        label="Llama 3.1 8B",
        provider="meta-llama",
        prompt_usd_per_mtok=0.05,
        completion_usd_per_mtok=0.08,
        context_window=131_072,
        latency_class=LatencyClass.REALTIME,
        quality=6,
        strengths=[TaskType.CLASSIFICATION, TaskType.EXTRACTION],
        notes="Widely-available fast baseline.",
    ),
    ModelSpec(
        model_id="openai/gpt-4o-mini",
        label="GPT-4o mini",
        provider="openai",
        prompt_usd_per_mtok=0.15,
        completion_usd_per_mtok=0.60,
        context_window=128_000,
        latency_class=LatencyClass.STANDARD,
        quality=8,
        strengths=[TaskType.REASONING, TaskType.CODE, TaskType.VALIDATION],
        notes="Independent vendor, highest price card here; for high-stakes cross-validation.",
    ),
]

ALL_MODELS: list[ModelSpec] = FREE_MODELS + LOW_COST_MODELS

_BY_ID: dict[str, ModelSpec] = {m.model_id: m for m in ALL_MODELS}

# Deterministic preference order for fallback chains: free first (cheapest),
# then ascending blended price.
_FALLBACK_ORDER: list[str] = [m.model_id for m in FREE_MODELS] + [
    m.model_id
    for m in sorted(
        LOW_COST_MODELS, key=lambda s: s.prompt_usd_per_mtok + s.completion_usd_per_mtok
    )
]


def get_model(model_id: str) -> ModelSpec | None:
    """Look up a model spec by OpenRouter slug."""
    return _BY_ID.get(model_id)


def require_model(model_id: str) -> ModelSpec:
    """Look up a model spec, raising if the slug is not in the catalog."""
    spec = _BY_ID.get(model_id)
    if spec is None:
        from nexus.errors import ModelNotAvailableError

        raise ModelNotAvailableError(
            f"Model '{model_id}' is not in the NEXUS catalog",
            model_id=model_id,
            known_models=sorted(_BY_ID),
        )
    return spec


def list_models(*, free_only: bool = False) -> list[ModelSpec]:
    """All catalog entries, optionally restricted to the zero-cost tier."""
    return [m for m in ALL_MODELS if m.is_free] if free_only else list(ALL_MODELS)


def blended_price(spec: ModelSpec) -> float:
    """A single comparable price signal (assumes a 3:1 prompt:completion ratio)."""
    return 0.75 * spec.prompt_usd_per_mtok + 0.25 * spec.completion_usd_per_mtok


def fallback_chain(primary: str, *, free_only: bool = False, limit: int = 3) -> list[str]:
    """Ordered degradation path for ``primary``.

    Prefers a *different provider* first, so a provider-wide outage or rate limit
    does not take out the whole chain.
    """
    primary_spec = get_model(primary)
    pool = [
        mid
        for mid in _FALLBACK_ORDER
        if mid != primary and (not free_only or _BY_ID[mid].is_free)
    ]
    if primary_spec is not None:
        pool.sort(key=lambda mid: 0 if _BY_ID[mid].provider != primary_spec.provider else 1)
    return pool[:limit]


def catalog_summary() -> list[dict[str, object]]:
    """Serialisable catalog view for the ``/v1/models`` endpoint and demo UI."""
    return [
        {
            "model_id": m.model_id,
            "label": m.label,
            "provider": m.provider,
            "is_free": m.is_free,
            "prompt_usd_per_mtok": m.prompt_usd_per_mtok,
            "completion_usd_per_mtok": m.completion_usd_per_mtok,
            "context_window": m.context_window,
            "latency_class": m.latency_class.value,
            "quality": m.quality,
            "strengths": [s.value for s in m.strengths],
            "notes": m.notes,
        }
        for m in ALL_MODELS
    ]
