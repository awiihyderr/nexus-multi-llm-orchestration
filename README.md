# NEXUS — Enterprise Multi-LLM Orchestration & Agent Runtime

A locally runnable, production-structured platform for **multi-LLM orchestration**
and **stateful AI agents**: a cost-governed model gateway over OpenRouter, a
LangGraph multi-agent runtime with a human-approval interrupt, an MCP tool
plane, hybrid retrieval with enforced citation grounding, and multi-tenant
permission isolation.

It runs **fully offline by default** via a deterministic mock provider, so the
complete test suite and evaluation harness execute repeatedly at **$0.00**.

> **This is a personal engineering project**, built to explore and demonstrate
> the infrastructure patterns below. It is not a product, not deployed, and has
> never run against real customer data. See [Limits](#limits-and-scope) before
> drawing conclusions from it.

---

## What it does

| Capability | Implementation |
| --- | --- |
| **Multi-LLM orchestration** | Deterministic task/cost/latency-aware router over 11 OpenRouter models (9 providers). Four execution patterns: independent, parallel, sequential, collaborative-with-adjudication. |
| **Cost governance** | Three hard pre-flight guards (per-request, per-tenant, global). Append-only USD ledger. Two-track accounting: *billable* vs *shadow* cost. |
| **Stateful agents** | LangGraph `StateGraph`, 11 nodes, SQLite checkpointer, typed state with explicit reducers. Planner, deterministic Routing Supervisor, four domain specialists, Reviewer/Validator. |
| **Human-in-the-loop** | A real `interrupt()` at an approval gate. Approve / reject / **edit-and-approve**, with the edited payload re-validated. Threads resume from checkpoint. |
| **MCP tool plane** | Official MCP SDK server over JSON-RPC stdio, plus an in-process transport sharing one registry. Five tools with JSON Schema validation, scope checks and risk tiers. |
| **Agentic RAG** | BM25 + dense hybrid retrieval, reciprocal-rank fusion, **pre-retrieval ACL filtering**, and citation grounding scored for coverage and faithfulness. |
| **Multi-tenancy** | Tenant/role/group isolation enforced at the data-access boundary, per-tenant budgets and RPM quotas, API-key auth. |
| **Evaluation** | 42 declarative cases across routing, RAG, tools, HITL and ACL isolation; 211 assertions; quantitative report. |
| **Observability** | Structured JSON logs with trace/request/span IDs, per-node timings, in-process metrics, health/readiness endpoints. |

---

## Architecture

```
                        ┌──────────────────────────────────────┐
  X-API-Key  ──────────▶│  FastAPI  ·  demo UI  ·  OpenAPI     │
  (tenant/role/groups)  └───────────────┬──────────────────────┘
                                        ▼
                        ┌──────────────────────────────────────┐
                        │  LangGraph agent runtime (11 nodes)  │
                        │  plan → route → retrieve → tools →   │
                        │  specialist → validate → APPROVE →   │
                        │  execute        (SQLite checkpoints) │
                        └───┬──────────┬───────────┬───────────┘
                            ▼          ▼           ▼
                   ┌────────────┐ ┌─────────┐ ┌──────────────┐
                   │ Model      │ │ MCP     │ │ Hybrid RAG   │
                   │ gateway    │ │ tools   │ │ BM25 + dense │
                   │ route/meter│ │ JSON-RPC│ │ ACL + cites  │
                   │ budget cap │ │ stdio   │ │              │
                   └─────┬──────┘ └────┬────┘ └──────┬───────┘
                         ▼             ▼             ▼
                   OpenRouter    enterprise     SharePoint / M365
                   11 models     tool handlers  mock connectors
                   9 providers
```

A request carries an `X-API-Key` that resolves to a `Principal` (tenant, role,
ACL groups, capability scopes). Every authorisation decision downstream reads
that object rather than a raw header.

The **agent runtime** is a LangGraph state machine: a Planner produces a typed
plan, a *deterministic* Routing Supervisor dispatches each step to retrieval,
MCP tools or a domain specialist, and a Reviewer/Validator scores citation
grounding and cross-checks the answer against a model from a different provider.
If the plan implies a side effect, the run **interrupts**, checkpoints its state,
and waits for a human decision.

Every LLM call goes through one **model gateway** that routes on
task/cost/latency, enforces three hard budget guards *before* egress, meters
tokens and USD into an append-only ledger, and fails over across providers.

Retrieval is **hybrid** (BM25 + dense, reciprocal-rank fused) with ACL
evaluation applied as a *pre-filter*, so unauthorised chunks never enter the
candidate set. Answers carry `[n]` markers resolving to document id, section,
version and excerpt.

A design principle that emerged from testing and is now applied throughout:
**a model's classification may add scope, never remove it.** Model-inferred
signals (domain, risk, step focus) can widen the evidence set or raise the safety
bar; only the caller and the authenticated principal can narrow anything.

Full rationale and trade-offs: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Layout

```
src/nexus/
  config.py        validated settings; every tunable, no stray os.environ
  errors.py        typed errors with codes → one HTTP mapping point
  prompting.py     prompt + <context> wire format (shared with the mock provider)
  schemas/         Pydantic contracts: API, state and persistence
  gateway/         catalog · router · budget · cache · mock · openrouter · orchestrator
  rag/             chunking · embeddings · bm25 · vector store · retriever · grounding
  mcp_layer/       registry · MCP stdio server · dual-transport client · tools/
  agents/          state · graph · runtime · nodes/{planning,retrieval,execution,review,hitl}
  connectors/      DocumentConnector protocol · SharePoint mock · Graph facade
  api/             app · deps · middleware · routes/
  tenancy/         tenant + principal resolution, quotas, demo seed
  persistence/     SQLite schema + tenant-scoped repositories
  observability/   structured logging · trace/span context · metrics
data/sample_docs/  10 synthetic documents with ACL + version front matter
evals/             declarative cases, harness, report renderer
scripts/           probe_models.py · live_verify.py
tests/             391 tests
web/index.html     single-file demo UI
```

---

## Verified results

Measured on this machine, offline, with no API calls. Reproduce with the
commands in [Running it](#running-it).

### Test suite

```
$ python -m pytest
391 passed in 88.23s
```

| File | Tests | Covers |
| --- | --- | --- |
| `tests/test_api.py` | 66 | auth, scopes, 40+ endpoints, webhooks, HMAC signatures |
| `tests/test_evals.py` | 58 | the eval harness itself, plus regression tests |
| `tests/test_rag.py` | 56 | chunking, embeddings, BM25, fusion, ACL matrix, grounding |
| `tests/test_platform.py` | 55 | config, tenancy, quotas, persistence, connectors, tracing |
| `tests/test_gateway.py` | 53 | catalog, routing, budget guards, cache, breaker, 4 patterns |
| `tests/test_agents.py` | 49 | graph topology, state, patterns, tool use, full HITL flow |
| `tests/test_mcp.py` | 35 | registry, schemas, scopes, handlers, real stdio transport |

### Evaluation harness

```
$ python -m evals.runner
```

| Metric | Result |
| --- | --- |
| Cases passed | **42 / 42 (100 %)** |
| Assertions passed | **211 / 211 (100 %)** |
| Routing accuracy | 100 % |
| RAG case pass rate | 100 % |
| Mean citation coverage | 100 % |
| Mean citation faithfulness | 94.5 % |
| Mean document recall | 100 % |
| Tool accuracy | 100 % |
| HITL correctness | 100 % |
| ACL isolation | 100 % — 17 leak checks, **0 leaks** |
| Billable spend | **$0.00** |
| Shadow cost (what live would have cost) | $0.000291 |
| Tokens | 110,715 |

Per suite: routing 7/7 · RAG 10/10 · tools 9/9 · HITL 8/8 · ACL 8/8.

Two of the eight ACL cases are **control cases** that require permitted access
to still work — without them, a system that returned nothing at all would score
100 % on isolation.

### Live API verification (optional, opt-in)

`scripts/live_verify.py` exercises the same paths against the real OpenRouter
API. On the most recent cold-cache run on this machine it completed **11/11
steps for $0.00008915** of billable spend, with free-tier models carrying the
workflow and two deliberately tiny paid calls proving that non-zero cost
metering works. Raw evidence: [`docs/live-verification.json`](docs/live-verification.json).

This step is **not** required to use the project and is skipped by default.

---

## Running it

Requires Python 3.11+.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # macOS/Linux

cp .env.example .env         # MOCK_LLM=true by default → fully offline, $0.00
export PYTHONPATH=src        # Windows: set PYTHONPATH=src
```

No API key is needed for anything below.

### Tests and evaluation, offline

```bash
python -m pytest                    # 391 tests, deterministic, $0.00
python -m evals.runner              # 42 eval cases → evals/reports/
python -m evals.runner --suite acl  # a single suite
python -m ruff check src evals scripts tests
```

Test isolation is enforced in `tests/conftest.py`, which pins `MOCK_LLM=true`
and redirects the database, checkpointer and response cache into a temporary
directory before anything is imported. Tests that would make billable calls are
marked `live` and skipped unless `--run-live` is passed.

### The demo

```bash
python -m nexus.cli seed            # demo tenants + API keys
python -m nexus.cli status
python -m nexus.cli serve           # http://127.0.0.1:8000 — demo UI + /docs
```

### CLI tour

```bash
# ACL-filtered hybrid retrieval, as two different principals
python -m nexus.cli search "billable rate for a principal engineer" \
    --api-key nexus-demo-acme-contractor       # restricted doc is invisible
python -m nexus.cli search "billable rate for a principal engineer" \
    --api-key nexus-demo-acme-lead             # restricted doc ranks first

# Full multi-agent run with citations
python -m nexus.cli run "What lateral system and drift limit apply to a 24 m \
tall Risk Category II building?"

# Human-in-the-loop: pauses, then resumes on your decision
python -m nexus.cli run "Submit the permit application for project TOWER-12 in \
Travis County." --api-key nexus-demo-globex-permit
python -m nexus.cli approvals --api-key nexus-demo-globex-permit
python -m nexus.cli decide <approval_id> approve --api-key nexus-demo-globex-permit

# MCP tools over real JSON-RPC stdio
python -m nexus.cli call lookup_building_code \
    --args '{"jurisdiction":"travis-county-tx","topic":"review_timeline"}' \
    --transport mcp-stdio --api-key nexus-demo-globex-permit

python -m nexus.cli usage           # token + cost ledger
```

### Going live (costs money)

```bash
MOCK_LLM=false python scripts/probe_models.py            # free: one GET /models
MOCK_LLM=false python scripts/live_verify.py --max-spend 0.02
```

Set `OPENROUTER_API_KEY` in your own `.env` first. The verifier enforces its own
spend ceiling pre-flight and post-flight, caps output tokens, keeps free models
on the critical path, and caches every response so a re-run replays at $0.00.

### Demo principals

The seeded demo keys are **local fixtures, not secrets** — they authenticate
only against a local SQLite database of synthetic documents, are stored as
SHA-256 digests, and are listed by `GET /v1/admin/demo-keys`. ACL groups are
deliberately disjoint so isolation is demonstrable:

| API key | Tenant | Role | Can see |
| --- | --- | --- | --- |
| `nexus-demo-acme-lead` | acme-engineering | eng-lead | everything in Acme, incl. the restricted rate card |
| `nexus-demo-acme-engineer` | acme-engineering | engineer | Acme minus leadership-only |
| `nexus-demo-acme-contractor` | acme-engineering | contractor | `eng-all` documents only |
| `nexus-demo-globex-permit` | globex-construction | permitting_officer | Globex permitting/field only |
| `nexus-demo-admin` | acme-engineering | admin | wildcard scopes |

---

## Limits and scope

Stated plainly, because several of these would matter a great deal if this were
mistaken for production software.

- **Self-built personal project.** Written by one person to explore these
  patterns. Not a product, not deployed, no users, no production traffic, and
  not reviewed or operated by anyone else.
- **Not production-ready.** No multi-process deployment, no streaming responses,
  no migrations tooling, no log shipping, no secret rotation, no load testing,
  no SLOs. Several deliberate single-process choices (one guarded SQLite
  connection, an exact brute-force vector scan) are right for a local demo and
  wrong at scale.
- **The corpus is synthetic.** All 10 sample documents were written for this
  project. The document identifiers, codes, rates, setbacks and timelines are
  invented and are **not** reproductions of any real standard, building code or
  client document. Nothing in them should be used for engineering or permitting
  decisions.
- **The Microsoft 365 / SharePoint integration is a mock.** No external tenant
  is contacted and no credentials are required. It implements a real
  `DocumentConnector` protocol, and the Graph response envelope plus the ACL
  mapping (`acl_from_role_assignments`) are modelled and unit-tested — including
  fail-closed behaviour on unknown role definitions and sensitivity labels — but
  the live integration has never been built or run.
- **SQLite, not PostgreSQL.** The schema and repositories are written for a
  mechanical Postgres/pgvector migration (`docs/ARCHITECTURE.md` §8), but that
  migration has not been performed or tested.
- **The default embedder is not a neural model.** It is a deterministic hashing
  embedder (word unigrams, bigrams and character trigrams in a signed hash
  space), chosen so the corpus re-indexes infinitely at $0.00 and rankings stay
  reproducible. `Embedder` is a Protocol, so swapping in real embeddings is a
  one-class change — but this repository ships the hashing version.
- **Grounding metrics are lexical, not semantic.** Coverage counts claim
  sentences carrying a resolvable citation; faithfulness measures word overlap
  between a claim and the excerpt it cites. Both are cheap, deterministic and
  useful as regression signals, but neither is an entailment check — a
  well-worded unsupported claim can still score highly.
- **Agreement scoring is lexical too.** The parallel/collaborative agreement
  score is mean pairwise Jaccard similarity over content words, not semantic
  similarity.
- **Free-tier live latency is poor** — tens of seconds to minutes per step,
  dominated by queueing and rate-limit retries on free models. That is a
  property of the free tier, not the architecture; the cheapest paid model
  answered the same prompt in under a second on the measured run.
- **The demo UI was not visually verified in a browser.** Every endpoint its
  JavaScript calls was exercised against the running server (15 request sites,
  all returning 200, including a complete approve cycle), but the page itself
  was not rendered and screenshot-checked during development.
- **Model catalog drift is real.** `nexus/gateway/catalog.py` hard-codes model
  slugs and prices. `scripts/probe_models.py` reconciles them against the live
  `GET /models` endpoint, and it should be re-run before trusting any cost
  figure — when first written, six of nine catalog entries had already been
  retired upstream.

---

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | design decisions and trade-offs |
| [`docs/API.md`](docs/API.md) | endpoint reference with curl examples |
| [`docs/MODEL_VERIFICATION.md`](docs/MODEL_VERIFICATION.md) | live catalog, pricing and model-behaviour measurements |
| [`docs/diagrams/README.md`](docs/diagrams/README.md) | six Mermaid architecture diagrams |
| [`docs/live-verification.json`](docs/live-verification.json) | raw evidence from the live API run |
| [`PORTFOLIO_BRIEF.md`](PORTFOLIO_BRIEF.md) | longer write-up of the build and its measured results |

---

## Stack

Python 3.11+ · FastAPI · LangGraph 1.2 · MCP Python SDK 2.3 · Pydantic 2 ·
structlog · SQLite · OpenRouter (single LLM egress point)

## Licence

No licence is currently attached. All rights reserved by the author until one is
added.
