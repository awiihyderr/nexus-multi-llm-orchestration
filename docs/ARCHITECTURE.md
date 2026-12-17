# Architecture

Design decisions and the reasoning behind them. The code is the specification;
this document explains the *why*, especially where a cheaper option was
available and rejected.

## 1. Layering

```
api/                FastAPI transport, auth, error mapping
  agents/           LangGraph runtime — the orchestrator
    gateway/        model routing, metering, budget enforcement
    rag/            hybrid retrieval + citation grounding
    mcp_layer/      MCP tool plane
    connectors/     enterprise content adapters
      tenancy/          tenant + principal resolution
      persistence/      SQLite / Postgres-ready stores
      observability/    logging, trace context, metrics
```

Dependencies point strictly inward. `nexus/prompting.py` sits outside the
hierarchy on purpose: both the agent nodes and the offline mock provider must
agree on one `<context>` wire format, and giving that format a dependency-free
home is what keeps `MOCK_LLM=true` a faithful stand-in rather than a canned
string.

## 2. The model gateway

### Routing is a scoring function, not a model call

A "router LLM" costs money, adds latency, is non-deterministic and can
hallucinate a model that does not exist. Instead:

```
score = 0.40·capability + 0.35·cost + 0.25·latency
```

with hard constraints applied *before* scoring, so an affordable-but-unsuitable
model can never win on score alone:

| Constraint | Why it is hard, not scored |
| --- | --- |
| free-only mode | a cost policy, not a preference |
| context window | a longer prompt simply will not fit |
| `min_viable_output_tokens` | below it, the model returns *nothing* (see §2.3) |
| per-request cost ceiling | the budget guard's tightest limit |
| `exclude_models` | caller-supplied independence requirement |

Consequences worth having: routing is free, reproducible, explainable (every
decision carries the candidate set, per-candidate rejection reasons and the
winning score), and assertable — the eval suite scores "routing accuracy"
because the same inputs always produce the same model.

`QUALITY_BIAS` is where the product judgement lives: a classification step is
weighted 0.15 toward quality, a permitting analysis 0.85. Change that table and
the cost profile of the whole platform changes.

### Three budget guards, all pre-flight

| Guard | Scope | Source of truth |
| --- | --- | --- |
| per-request | one call | `MAX_COST_PER_REQUEST_USD` |
| per-tenant | tenant lifetime | `SUM(cost_usd)` from the ledger |
| global | installation | `SUM(cost_usd)` from the ledger |

All three reason about **worst-case** cost — prompt tokens plus the clamped
`max_output_tokens` at full price — so a longer-than-expected completion cannot
push spend past a limit. Mock and cache paths skip the guards because they are
provably free. A budget denial is never silently downgraded to a cheaper model:
it raises.

### Two-track cost accounting

`TokenUsage` carries both `estimated_cost_usd` (actually billable; zero for
mock and cache) and `shadow_cost_usd` (what the same call would have cost live).
This is what makes offline development cost-*aware* rather than cost-blind: you
can see the price of a workflow before ever enabling live mode, and the eval
report quotes both.

### Reasoning floors — a measured constraint

The free tier is now dominated by reasoning models that stream a separate
chain-of-thought channel and return **empty `content`** when the completion
budget runs out before they finish thinking. Measured (see
[`MODEL_VERIFICATION.md`](MODEL_VERIFICATION.md)):

| Model | Content at 128 tokens | at 512 |
| --- | --- | --- |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | yes | yes |
| `recursive/flint-v1.1:free` | **empty** | yes |
| `liquid/lfm-3-1.7b:free` | **empty** | yes |
| `nvidia/nemotron-3.5-lightning:free` | **empty** | **empty** |

Two responses in the design:

1. `ModelSpec.min_viable_output_tokens` records the measured floor and the
   router treats it as a hard constraint. Sending a model a budget it cannot
   answer within is a guaranteed empty answer, not a gamble.
2. `OpenRouterClient._parse` raises a **retryable** error on empty content, so
   the gateway fails over to the next model instead of handing a caller an empty
   string. This was found by live verification: the first run reported eleven
   green steps while several free models had returned nothing at all.

`DEFAULT_MAX_OUTPUT_TOKENS` is 512 rather than 256 for the same reason — a
smaller default would push routine work onto the paid tier for no quality gain.

### Execution patterns

| Pattern | Shape | When it earns its cost |
| --- | --- | --- |
| `independent` | 1 model | the default |
| `parallel` | *N* provider-diverse models, concurrent | you need an agreement signal |
| `sequential` | cheap draft → stronger refine | bulk work is cheap, polish is not |
| `collaborative` | parallel generation + independent adjudication | high-stakes answers |

Provider diversity is enforced, not hoped for: `rank()` picks one model per
provider family first, because two sizes of the same model share failure modes
and therefore do not constitute a check on each other.

**Independence is protected through failover.** A pinned adjudicator that gets
rate-limited would otherwise fail over down the chain and land on one of the
generators — a model grading its own answer. `exclude_models` keeps the
generators out of the judge's fallback chain, and if *every* independent model
is unavailable the pattern **degrades explicitly**:

```
DEGRADED: 2 independent models answered with 76% lexical agreement, but no
independent adjudicator was available, so the highest-ranked answer is
returned unadjudicated.
```

Failing the request would be worse; pretending it adjudicated would be much
worse.

Agreement is lexical Jaccard similarity over content words. Deliberately
model-free: it costs nothing, it is deterministic, and it answers the
operational question ("did independent models converge?") well enough to gate a
retry or escalate to a human.

## 3. The agent runtime

### Topology

```
intake → planner → supervisor ⇄ {retrieve, tools, specialist}
                        │ (plan exhausted)
                        ▼
                    validator → propose_action → approval_gate → execute_action
                        │              │              │              │
                        └──────────────┴──────────────┴──────────────┴──→ finalize
```

Four deliberate properties:

- **The supervisor is a hub, not a chain.** Adding a capability is one edge
  pair, not a pipeline rewrite.
- **The supervisor is not an LLM call.** It is a deterministic dispatcher over
  the plan with an iteration ceiling. Control flow is therefore testable, free,
  and cannot invent a nonexistent agent — the failure mode of
  supervisor-as-LLM designs.
- **Validation runs once, after the plan is exhausted.** An earlier revision
  validated after every step, which bought an extra cross-check call per step
  and no extra signal.
- **Every path terminates at `finalize`**, so exactly one place decides terminal
  status and emits the completion event.

### State

A `TypedDict` with explicit reducers: list-append for accumulating channels
(`findings`, `tool_invocations`, `routing_decisions`, `errors`), additive for
`usage`, last-write-wins for scalars. Only JSON-serialisable values are stored —
no gateway handles, no live retriever, no `Principal` objects. The principal is
*reconstructed* from state fields on each node entry, which is precisely what
lets a thread resume in a different process after a human approval and still
execute under the identity and scopes it started with.

### Citation numbering is run-stable

Each plan step retrieves for its own focus, and the retriever numbers its own
results from `[1]`. Replacing the citation list per step made a marker written
during step 1 resolve to step 3's documents — the answer looked cited but the
references were wrong, which is worse than no citations at all. Retrieval now
*merges* by `chunk_id`: evidence already seen keeps its marker, new evidence
takes the next free one, and the specialist prompt carries those markers
explicitly.

Found by live verification, where a three-step plan produced 12% coverage.

### Human-in-the-loop

The gate is the only place a side effect can occur, and it cannot be bypassed.

`propose_action` and `approval_gate` are **separate nodes** for a specific
reason: a resumed node re-executes from the top, so any work placed before
`interrupt()` runs twice. One combined node inserted a duplicate approval row on
every resume. Keeping the gate's pre-interrupt body empty makes resumption
idempotent, and a regression test pins it.

The gate is also **not defeasible by model judgement**. During live
verification a free-tier planner read *"Submit the permit application for
project TOWER-12"* and returned `requires_action: false`, which would have
skipped the gate. A deterministic `detect_side_effect()` pattern table now runs
alongside the model's own classification, and the two are OR-ed: either signal
requires approval, neither can waive it. A safety control that a model can
switch off is not a control.

An **edited payload is re-validated** through the MCP registry's schema and
scope checks before execution. A human-typed payload is still untrusted input.

### Degradation, not silence

Three places deliberately degrade and say so, rather than failing or
pretending:

| Situation | Behaviour |
| --- | --- |
| no independent adjudicator | `DEGRADED:` verdict, answer still returned |
| judge unreachable in the validator | `cross_check_models` is empty, never the drafter |
| grounding check fails | a **Grounding warning** is appended to the answer text |

The last one matters: a grounding failure recorded only in a response field is
invisible to whoever reads the answer.

## 4. Retrieval

### Why hybrid, concretely

Engineering and permitting queries are full of exact identifiers — `ASCE 7-22`,
`Table 12.2-1`, `IBC 1607`, `SOP-014`. Those are exactly the tokens a dense
vector blurs and a lexical index nails. Equally, `setback` / `setbacks` /
`set-back` need to land together, which BM25 alone will not do.

Fusion is **reciprocal rank fusion blended with normalised scores**:

```
fused = 0.60·RRF + 0.40·normalised_score
```

RRF (`1/(k+rank)`, `k=60`) is rank-based and therefore immune to the fact that
BM25 scores are unbounded while cosine scores live in `[-1, 1]` — the reason
naive score addition fails at hybrid search. The normalised-score term preserves
margin information that pure rank fusion discards.

### ACL enforcement is a pre-filter, not a post-filter

Permissions are evaluated *before* ranking and passed into both retrievers as a
predicate. Post-filtering would be wrong in two ways: unauthorised chunks would
occupy slots in the top-k (silently reducing recall for the caller), and a rank
gap would leak the existence of documents the caller cannot see.

`RetrievalResult.acl_filtered_count` reports how many chunks were excluded, so
"the permission filter ran" is observable rather than assumed. The eval suite
has eight ACL cases, two of which are **control cases** proving the system is
not simply blocking everything — without those, a system that returned nothing
would score 100% on isolation.

### The embedder is honest about what it is

The default is a deterministic hashing embedder — word unigrams, bigrams and
character trigrams in a signed hash space — not a transformer. Chosen because
the corpus can be re-indexed infinitely at $0.00, rankings are reproducible, and
character trigrams give real morphological generalisation. `Embedder` is a
Protocol; swapping in OpenRouter or `sentence-transformers` embeddings is a
one-class change and nothing else in the system knows.

### A model's classification may add scope, never remove it

The planner emits a `domain`, and an early revision used it to filter
retrieval. Live, it classified *"what lateral system and drift limit apply to a
24 m building?"* as `engineering` — defensible — and the filter then excluded
`ARCH-001`, the architecture-domain document that actually holds the answer. The
run cited wind-load and rate-card evidence instead, and coverage fell to 25 %.

The rule that followed applies across the whole system:

| Signal | Source | May narrow scope? |
| --- | --- | --- |
| ACL (tenant / role / groups) | authenticated principal | **yes** — the one hard filter |
| `domain_hint` | the caller's own request | yes |
| planner `domain` | a model | no — drives an *additive* retrieval pass |
| planner `requires_action` | a model | no — can escalate to the gate, never waive it |
| step description | a model | no — a *secondary* query, never a replacement |

Everything a model infers is treated as a hint that can widen the evidence set
or raise the safety bar. Only the caller and the authenticated principal get to
narrow anything.

### Grounding is measured, not asserted

Two numbers, both computed locally with no model call, on every response:

- **coverage** — fraction of claim sentences carrying a citation marker.
  Interrogatives, explicit refusals and hedging boilerplate are excluded so a
  well-behaved answer is not punished for its caveats.
- **faithfulness** — for each cited sentence, the share of its content words
  present in the excerpt it cites, averaged. This catches the failure citations
  are supposed to prevent: a real marker on a claim the source does not support.

An honest "no evidence, no answer" counts as grounded. An *empty* answer does
not — that is a failure, and an early version wrongly scored it as grounded.

## 5. The MCP tool plane

One registry, two transports. The MCP server is a thin protocol adapter over
`ToolRegistry`, and the in-process client dispatches against the same registry,
so a tool cannot behave differently depending on which transport reached it. An
eval case and a test both assert the two agree.

Every tool declares four things, and the registry enforces them before any
handler runs:

| Declaration | Enforcement |
| --- | --- |
| `input_schema` | JSON Schema validated; invalid args never reach domain code |
| `required_scopes` | checked against the principal, not inside the handler |
| `risk` | at/above the HITL threshold ⇒ routed through the approval gate |
| `read_only` | `false` ⇒ cannot be invoked directly, even by an admin |

`POST /v1/tools/call` refuses a mutating tool with HTTP 409 and points at the
agent workflow. Letting that endpoint bypass the gate would make the gate
decorative.

The knowledge-search tool derives its ACL scope from the **authenticated
principal**, never from its arguments — and the schema has no tenant or group
parameter at all, so a caller cannot widen their own visibility. That is the
obvious attack on a naive "search" tool.

Handler failures return a `ToolResult` with `ok=False`; authorisation and
validation failures *raise*. One bad tool call degrades a plan step; a caller
error is surfaced immediately.

### Arguments must be satisfiable

The agent infers tool arguments without an extra LLM call, from an explicit
keyword table. The eval suite caught it proposing
`(city-of-austin-tx, submittal)` — a pair the code table does not hold, so a
guaranteed failure. `available_topics()` now constrains inference to
combinations that exist, and `resolve_jurisdiction()` uses an explicit alias
table rather than splitting the slug (which matched on the useless token
`city`).

## 6. Multi-tenancy

Tenant isolation is enforced **at the data-access boundary**: every repository
method takes a tenant scope, and a cross-tenant read raises
`PermissionDeniedError` rather than returning empty — a silent empty result is
how cross-tenant bugs hide.

API keys are stored only as SHA-256 digests. `Principal` carries role, ACL
groups and capability scopes; every authorisation decision downstream reads that
object, never a raw header. Swapping API keys for OIDC bearer tokens replaces
one dependency function (`require_principal`) and nothing else.

The two demo tenants have deliberately disjoint ACL groups, and the three Acme
principals sit at different privilege levels, so the same query demonstrably
returns different evidence per caller.

## 7. Observability

`TraceContext` is bound to a context variable per request, and a structlog
processor injects `trace_id` / `request_id` / `span_id` / `tenant_id` into every
log line — so correlation IDs never have to be threaded through call
signatures. The data model is OpenTelemetry-shaped (trace / span / parent /
attributes / duration), so swapping in an OTLP exporter is confined to `span()`.

Span trees are attached to the response, which is what makes the per-node
timeline in the demo UI and the eval report possible without a collector.

`contextvars` do not cross a `ThreadPoolExecutor` boundary, so the parallel
fan-out propagates the trace into worker threads explicitly.

## 8. Migration paths

| Local | Production | Change required |
| --- | --- | --- |
| SQLite store | PostgreSQL | swap the connection, `?` → `%s`; repositories unchanged |
| `SqliteSaver` | `PostgresSaver` | one line in `build_checkpointer` |
| In-memory vectors | pgvector | implement `VectorStore`; the `where` pre-filter becomes a SQL predicate |
| Hashing embedder | real embeddings | implement `Embedder` |
| API keys | OIDC / JWT | replace `require_principal` |
| SharePoint mock | Microsoft Graph | replace the private readers in `m365_graph_mock`; `acl_from_role_assignments` is already written and unit-tested |
| `BackgroundTasks` | Celery / Arq | the `jobs` table is already the durable record |
| Event table | webhook dispatcher | drain `events` and POST to tenant endpoints |
| In-process metrics | Prometheus | `METRICS.snapshot()` is already Prometheus-shaped |

The deliberately non-portable pieces are the single guarded SQLite connection
(right for one process, wrong for many) and the exact brute-force vector scan
(right for hundreds of chunks, wrong for millions).

## 9. What this build does not do

- No external Microsoft 365 / SharePoint / Teams / Outlook tenant is contacted,
  and no credentials for one are required.
- The sample corpus is synthetic; the identifiers, rates and timelines are
  invented.
- Streaming responses, multi-process deployment, log shipping and secret
  rotation are out of scope.
- Free-tier live latency is poor (tens of seconds; a 550B free model
  dominates). That is a property of the free tier, not of the architecture — the
  same workload on the cheapest *paid* model returns in 1–3 seconds for
  thousandths of a cent, and `latency_class` is the knob that chooses.
