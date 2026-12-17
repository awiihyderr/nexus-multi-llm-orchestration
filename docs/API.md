# API reference

Base URL `http://127.0.0.1:8000`. Interactive docs at `/docs`, schema at
`/openapi.json`, demo UI at `/`.

Authenticate every `/v1/*` call with a demo key:

```bash
export KEY=nexus-demo-acme-lead     # GET /v1/admin/demo-keys lists all five
alias nx='curl -s -H "X-API-Key: $KEY" -H "Content-Type: application/json"'
```

Every response carries `X-Request-ID`, `X-Trace-ID` and `X-Response-Time-Ms`.
Errors use one envelope:

```json
{ "error": { "code": "permission_denied", "message": "...", "details": {} } }
```

| Code | HTTP | Meaning |
| --- | --- | --- |
| `authentication_failed` | 401 | missing or unknown `X-API-Key` |
| `permission_denied` | 403 | principal lacks a scope, or crossed a tenant boundary |
| `budget_exceeded` | 402 | a spend ceiling would be breached — nothing was sent upstream |
| `quota_exceeded` | 429 | tenant RPM quota |
| `tool_validation_error` | 422 | arguments failed the tool's JSON Schema |
| `invalid_approval_state` | 409 | approval already decided, or `edit` with no payload |
| `model_not_available` | 503 | no catalog model satisfies the constraints |
| `upstream_llm_error` | 502 | every candidate model failed |

---

## Health & discovery

```bash
curl -s localhost:8000/health
curl -s localhost:8000/health/ready    # 503 if any subsystem is degraded
curl -s localhost:8000/v1/models       # price cards, latency classes, reasoning floors
curl -s localhost:8000/v1/admin/demo-keys
```

`/health/ready` checks `database`, `retrieval`, `mcp_tools`, `gateway` and
`connectors` independently, so a failure names the culprit.

---

## Model gateway

### Preview a routing decision — free, no model is called

```bash
nx -X POST localhost:8000/v1/gateway/route -d '{
  "prompt": "Classify this request",
  "task_type": "classification",
  "latency_class": "realtime"
}'
```

Returns the winner, the score, **every rejected candidate with its reason**, the
fallback chain and the worst-case cost. This is the cheapest way to demonstrate
cost-aware routing: it spends nothing.

### Run a completion under an execution pattern

```bash
nx -X POST localhost:8000/v1/gateway/complete -d '{
  "prompt": "Summarise the drift limit requirements.",
  "pattern": "collaborative",
  "fanout": 2,
  "max_output_tokens": 512,
  "require_free": true
}'
```

`pattern` ∈ `independent` | `parallel` | `sequential` | `collaborative`.
The response includes every participating model's output, the agreement score,
the adjudicator's verdict and aggregate usage. A `validator_verdict` beginning
`DEGRADED:` means no independent adjudicator was reachable.

---

## Agent workflow

### Run it

```bash
nx -X POST localhost:8000/v1/agents/run -d '{
  "query": "What lateral system and drift limit apply to a 24 m tall Risk Category II building?",
  "pattern": "independent",
  "latency_class": "standard",
  "allow_actions": false
}'
```

Response highlights:

| Field | What it carries |
| --- | --- |
| `status` | `completed` · `awaiting_approval` · `rejected` · `failed` |
| `answer` | grounded prose with `[n]` markers (plus a **Grounding warning** if validation failed) |
| `citations` | doc id, section, version, source system, excerpt, score |
| `plan` | the planner's steps and assigned specialists |
| `validation` | coverage, faithfulness, cross-check model, verdict |
| `tool_invocations` | tool, args, ok, latency, transport |
| `routing_decisions` | one per LLM call, with rationale |
| `usage` | tokens, billable USD, shadow USD |
| `steps` | per-node timings |
| `pending_approval` | the proposed action, when paused |

### Trigger the human-approval gate

```bash
export KEY=nexus-demo-globex-permit
nx -X POST localhost:8000/v1/agents/run -d '{
  "query": "Submit the permit application for project TOWER-12 in Travis County."
}'
# → status: awaiting_approval, pending_approval.approval_id: apr_...
```

### Background and history

```bash
nx -X POST localhost:8000/v1/agents/run-async -d '{"query":"..."}'   # 202 + job_id
nx localhost:8000/v1/agents/jobs/<job_id>
nx localhost:8000/v1/agents/runs
nx localhost:8000/v1/agents/runs/<run_id>
nx localhost:8000/v1/agents/threads/<thread_id>   # checkpoint + interrupt state
nx localhost:8000/v1/agents/graph                 # nodes and edges
```

---

## Approvals (human-in-the-loop)

```bash
nx localhost:8000/v1/approvals                       # pending, tenant-scoped
nx localhost:8000/v1/approvals/<approval_id>         # the proposed action
```

Deciding **resumes the interrupted thread in the same request**, so the response
is the completed run — not an acknowledgement.

```bash
# approve as proposed
nx -X POST "localhost:8000/v1/approvals/<id>/approve?reason=Verified"

# reject — nothing is executed
nx -X POST "localhost:8000/v1/approvals/<id>/reject?reason=Needs+QS+review"

# approve with a corrected payload (re-validated against the tool schema)
nx -X POST localhost:8000/v1/approvals/<id>/decision -d '{
  "decision": "edit",
  "reason": "Corrected valuation after QS review",
  "edited_payload": {
    "project_ref": "TOWER-12",
    "jurisdiction": "travis-county-tx",
    "declared_valuation_usd": 9750000,
    "documents": ["signed_application","construction_documents",
                  "structural_calculations","site_plan"]
  }
}'

nx localhost:8000/v1/approvals/threads/<thread_id>/history    # audit trail
```

An invalid edited payload fails validation and executes nothing — `edit` is not
a bypass.

---

## Retrieval

```bash
nx -X POST localhost:8000/v1/rag/search -d '{
  "query": "ASCE 7-22 Table 12.2-1 response modification coefficient",
  "top_k": 5,
  "dense_weight": 0.5
}'
```

Each hit exposes `scores.fused`, `scores.dense`, `scores.bm25`, the per-retriever
ranks and which retrievers matched — so you can see both signals contributing.
The envelope reports `visible_chunks` and **`acl_filtered_chunks`**.

Set `dense_weight` to `1.0` for pure dense or `0.0` for pure BM25 to show the
two signals ranking differently.

```bash
nx localhost:8000/v1/rag/documents                      # readable by this caller
nx localhost:8000/v1/rag/documents/ARCH-001/versions    # connector version history
nx localhost:8000/v1/rag/index/stats
nx "localhost:8000/v1/rag/connectors?include_graph_sample=true"
```

### Demonstrating ACL isolation

```bash
for k in nexus-demo-acme-lead nexus-demo-acme-contractor; do
  echo "== $k"
  curl -s -H "X-API-Key: $k" -H 'Content-Type: application/json' \
    -X POST localhost:8000/v1/rag/search \
    -d '{"query":"billable rate for a principal engineer","top_k":3}' \
    | python -c "import sys,json; d=json.load(sys.stdin); \
print(d['visible_chunks'],'visible,',d['acl_filtered_chunks'],'blocked:', \
[h['doc_id'] for h in d['hits']])"
done
```

The lead sees `ENG-030` first; the contractor never sees it at all.

---

## MCP tools

```bash
nx localhost:8000/v1/tools                                        # scope-filtered
nx localhost:8000/v1/tools/submit_permit_application/schema       # + risk tier
```

```bash
# read-only tool, in-process
nx -X POST localhost:8000/v1/tools/call -d '{
  "tool": "lookup_building_code",
  "arguments": {"jurisdiction":"travis-county-tx","topic":"review_timeline"}
}'

# the same call over real MCP JSON-RPC stdio (~2-5 s: spawns the server)
nx -X POST localhost:8000/v1/tools/call -d '{
  "tool": "lookup_building_code",
  "arguments": {"jurisdiction":"travis-county-tx","topic":"setbacks"},
  "transport": "mcp-stdio"
}'
```

A mutating tool is refused here with **409** and a pointer to the agent
workflow:

```bash
nx -X POST localhost:8000/v1/tools/call -d '{
  "tool": "submit_permit_application",
  "arguments": {"project_ref":"X-1","jurisdiction":"travis-county-tx",
                "declared_valuation_usd":1000}
}'
# 409: "...cannot be invoked directly. Run it through POST /v1/agents/run,
#       which routes it to the human-in-the-loop approval gate."
```

### Registered tools

| Tool | Scope | Risk | Read-only |
| --- | --- | --- | --- |
| `search_project_knowledge` | `rag:search` | low | yes |
| `list_available_documents` | `rag:search` | low | yes |
| `lookup_building_code` | `tools:invoke` | low | yes |
| `estimate_cost_schedule` | `tools:invoke` | low | yes |
| `submit_permit_application` | `tools:invoke` | **high** | **no** |

### Standalone MCP server

```bash
NEXUS_API_KEY=nexus-demo-acme-lead PYTHONPATH=src \
  python -m nexus.mcp_layer.server      # speaks MCP JSON-RPC on stdio
```

---

## Admin & observability

```bash
nx localhost:8000/v1/admin/usage           # this tenant: calls, tokens, cost
nx localhost:8000/v1/admin/budget          # all three guards + headroom
nx localhost:8000/v1/admin/quota           # budget utilisation + RPM
nx localhost:8000/v1/admin/metrics         # counters + latency histograms
nx localhost:8000/v1/admin/gateway         # mode, cache, circuit breakers
nx localhost:8000/v1/admin/events          # the webhook delivery queue

export KEY=nexus-demo-admin                # admin-only
nx localhost:8000/v1/admin/usage/global
nx localhost:8000/v1/admin/tenants
```

---

## Webhooks

```bash
nx -X POST localhost:8000/v1/webhooks/events -d '{
  "event_type": "document.updated",
  "source_system": "sharepoint_mock",
  "payload": {"doc_id": "ARCH-001"},
  "trigger_query": "Summarise what changed in ARCH-001 and who must re-approve it."
}'
```

Returns `202` with `triggered_run` (run id, status, approval id if it paused).
The event is persisted *before* any work is queued, so the trigger stays
auditable even if the run fails.

Signature verification is HMAC-SHA256 over the raw body, enabled by setting
`NEXUS_WEBHOOK_SECRET`:

```bash
curl -s localhost:8000/v1/webhooks/signature-recipe
```
