# Model verification

Everything in `nexus/gateway/catalog.py` — slugs, prices, context windows and
reasoning floors — was measured against the live OpenRouter API rather than
assumed. This document records what was measured, what it changed, and how to
re-run it.

```bash
MOCK_LLM=false python scripts/probe_models.py            # free: one GET /models
MOCK_LLM=false python scripts/probe_models.py --list-free
MOCK_LLM=false python scripts/live_verify.py --max-spend 0.02
```

## 1. Catalog drift — why the probe exists

The first catalog was written from prior knowledge of commonly-available
OpenRouter models. The probe's first run disagreed with almost all of it:

| Catalog slug (as written) | Upstream |
| --- | --- |
| `meta-llama/llama-3.3-70b-instruct:free` | **retired** |
| `deepseek/deepseek-chat-v3-0324:free` | **retired** |
| `qwen/qwen-2.5-7b-instruct:free` | **retired** |
| `mistralai/mistral-7b-instruct:free` | **retired** |
| `google/gemma-2-9b-it:free` | **retired** |
| `google/gemini-2.0-flash-001` | **retired** |
| `meta-llama/llama-3.1-8b-instruct` | present, price drifted `$0.02/$0.03` → `$0.05/$0.08` |
| `mistralai/mistral-nemo` | present, price drifted `$0.04/$0.08` → `$0.029/$0.030` |
| `openai/gpt-4o-mini` | present, price matched |

**Six of nine slugs were dead and two prices were wrong.** A hand-written price
card without a reconciliation step is a cost-estimation bug waiting to happen —
which is the whole argument for `scripts/probe_models.py` existing and being run
before any live work.

The catalog was rebuilt from the live listing (439 models advertised, 15
zero-cost) and now reconciles clean:

```
Catalog is in sync with upstream pricing.
```

## 2. Reasoning floors — the finding that changed the design

Current free-tier models are predominantly *reasoning* models. They stream a
separate chain-of-thought channel (`message.reasoning`) and, if the completion
budget is exhausted before they finish thinking, return **`content: ""`** with
`finish_reason: "length"`.

Measured with a short grounded prompt at two budgets:

| Model | 128 tokens | 512 tokens | Notes |
| --- | --- | --- | --- |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | content (88 chars) | content | answers from 128 |
| `google/gemma-4-31b-it:free` | HTTP 429 | HTTP 429 | heavily rate-limited |
| `google/gemma-4-26b-a4b-it:free` | HTTP 429 | HTTP 429 | heavily rate-limited |
| `recursive/flint-v1.1:free` | **empty** (`length`) | content (67 chars, 265 completion tokens) | needs ≥ 512 |
| `liquid/lfm-3-1.7b:free` | **empty** (`length`) | content (105 chars, 292 completion tokens) | needs ≥ 512 |
| `nvidia/nemotron-3.5-lightning:free` | **empty** | **empty** (512 completion tokens, all reasoning) | needs > 512 |
| `openrouter/free` | content (71 chars) | content | auto-routed |

Three design changes followed:

1. **`ModelSpec.min_viable_output_tokens`** records each measured floor, and the
   router treats it as a hard constraint alongside the context window. Sending a
   model a budget it demonstrably cannot answer within is not a gamble worth
   taking. `nvidia/nemotron-3.5-lightning:free` carries a floor of 1024 and is
   therefore excluded under the default 512-token hard cap — correct, and
   visible in the routing decision's rejection list.

2. **Empty content is a failure, not a success.** `OpenRouterClient._parse`
   raises a *retryable* error when `content` is empty, so the gateway fails over
   to the next model in the chain instead of returning an empty answer. Before
   this, the first live verification run reported 11/11 green while several
   steps had produced nothing at all.

3. **`DEFAULT_MAX_OUTPUT_TOKENS` was raised from 256 to 512.** At 256 most of
   the free tier is ineligible, which pushes routine work onto the paid tier for
   no quality gain.

## 3. Current catalog, as verified

| Model | Provider | Free | $/Mtok in · out | Context | Latency | Quality | Min out |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | nvidia | yes | 0 · 0 | 1 000 000 | batch | 9 | 128 |
| `google/gemma-4-31b-it:free` | google | yes | 0 · 0 | 262 144 | standard | 8 | 128 |
| `recursive/flint-v1.1:free` | recursive | yes | 0 · 0 | 262 144 | standard | 7 | 512 |
| `google/gemma-4-26b-a4b-it:free` | google | yes | 0 · 0 | 262 144 | realtime | 7 | 128 |
| `nvidia/nemotron-3.5-lightning:free` | nvidia | yes | 0 · 0 | 1 000 000 | realtime | 7 | 1024 |
| `liquid/lfm-3-1.7b:free` | liquid | yes | 0 · 0 | 262 144 | realtime | 4 | 512 |
| `openrouter/free` | openrouter | yes | 0 · 0 | 200 000 | standard | 6 | 128 |
| `upstage/solar-mini-4-5` | upstage | no | 0.01 · 0.04 | 524 288 | realtime | 6 | 32 |
| `mistralai/mistral-nemo` | mistralai | no | 0.029 · 0.030 | 131 072 | standard | 7 | 32 |
| `meta-llama/llama-3.1-8b-instruct` | meta-llama | no | 0.05 · 0.08 | 131 072 | realtime | 6 | 32 |
| `openai/gpt-4o-mini` | openai | no | 0.15 · 0.60 | 128 000 | standard | 8 | 32 |

Nine providers, so a parallel fan-out or a cross-check can draw on genuinely
independent model families.

`quality` is hand-scored, and is the one subjective column. It encodes the
author's judgement of reasoning strength and is what `QUALITY_BIAS` trades
against cost; it is not a benchmark result.

## 4. Observed live behaviour

From `docs/live-verification.json` (full cold-cache run, hardened assertions):

**Grounded answers.** `google/gemma-4-31b-it:free`, free, 305 prompt + 57
completion tokens, 3.2 s:

> A 24 m tall building shall employ a dual lateral system combining moment
> frames with shear walls or braced frames [1]. For a Risk Category II
> structure, the inter-storey drift under the design earthquake shall not exceed
> 0.020 times the storey height [2].

**Cost metering is real.** `upstage/solar-mini-4-5`, 349 + 64 tokens →
`$0.00000605`. `openai/gpt-4o-mini`, 298 + 64 tokens → `$0.00008310`. Both match
the price card exactly.

**Structured planning works on the free tier.**
`nvidia/nemotron-3-ultra-550b-a55b:free` returned valid plan JSON with
`domain: permitting`, `requires_action: true`,
`action_type: submit_permit_application`.

**Parallel agreement is meaningful.** Two provider-diverse free models answered
the same grounded prompt with **75.9 %–100 %** lexical agreement across runs —
high enough to indicate convergence, and variable enough to be a real signal
rather than a constant.

### Latency: the honest number

| Path | Observed |
| --- | --- |
| Offline deterministic mode | 98 ms mean / 187 ms p95 per eval case |
| Cheapest paid model, live | 0.8–3.3 s |
| Free tier, live | 5 s – 2.3 min per step |

Free-tier latency is dominated by queueing on a 550 B model and by 429 retries,
not by the architecture. `latency_class` is the knob: asking for `realtime`
moves work to models that answer in about a second, for thousandths of a cent.

## 5. Defects found by live verification

Live running surfaced seven defects that offline tests had not, each now fixed
and pinned by a regression test:

| # | Defect | Fix |
| --- | --- | --- |
| 1 | Six catalog slugs retired, two prices wrong | rebuilt catalog; `probe_models.py` reconciles |
| 2 | Reasoning models returned empty content, counted as success | empty content raises a retryable error → failover; `min_viable_output_tokens` as a hard constraint |
| 3 | Planner JSON truncated at the token cap was discarded entirely | `repair_truncated_json()` salvages the complete prefix |
| 4 | Planner returned `requires_action: false` for *"Submit the permit application"* — the approval gate would have been skipped | deterministic `detect_side_effect()` OR-ed with the model's judgement; model can only escalate |
| 5 | A rate-limited adjudicator failed over onto one of the generators — a model grading its own answer | `exclude_models` keeps drafters out of the judge's fallback chain; explicit `DEGRADED:` verdict when no independent judge is reachable |
| 6 | Multi-step plans renumbered citations from `[1]` each step, so early markers resolved to later documents (12 % coverage observed) | retrieval merges citations by `chunk_id` with run-stable markers |
| 7 | The planner's **inferred** domain was applied as a hard retrieval filter. A lateral-system question was classified `engineering` — defensible — which excluded `ARCH-001`, the architecture-domain document holding the answer. The run cited wind-load and rate-card evidence instead and coverage fell to 25 % | only a *caller-supplied* `domain_hint` filters retrieval; the planner's domain now drives an **additive** pass that can only widen the evidence set |

Defects 4 through 7 are the ones worth dwelling on: each produced output that
*looked* correct. A skipped safety gate, a self-reviewed answer, a confidently
mis-cited response and an authoritative answer built on the wrong documents are
exactly the failures that a green test suite and a plausible-looking answer will
not reveal — only live execution with substantive assertions did.

Defect 7 is the clearest case of a general rule this build now follows:
**a model's classification may add scope, never remove it.** The same rule
governs the approval gate (defect 4) — model judgement can escalate to a human
but cannot waive the gate — and it is why the ACL pre-filter is the one filter
that *is* hard: it comes from the authenticated principal, not from a model.
