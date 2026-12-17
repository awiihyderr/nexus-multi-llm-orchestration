# Architecture diagrams

Mermaid sources for the portfolio visuals. Render them at
[mermaid.live](https://mermaid.live) (paste, then **Actions → PNG**) or in any
Markdown viewer with Mermaid support. Export at 2× for a crisp Upwork/Fiverr
thumbnail.

Suggested export order — diagram 1 is the strongest single image for a
portfolio cover.

---

## 1. System architecture

```mermaid
flowchart TB
    subgraph CLIENT["Clients"]
        UI["Demo UI<br/>(single-file HTML)"]
        CLI["nexus CLI"]
        EXT["External system<br/>(webhook)"]
    end

    subgraph API["FastAPI — API-first, multi-tenant"]
        AUTH["X-API-Key → Principal<br/>tenant · role · groups · scopes"]
        MW["Tracing middleware<br/>request_id · trace_id · span tree"]
        R1["/v1/agents"]
        R2["/v1/approvals"]
        R3["/v1/rag"]
        R4["/v1/tools"]
        R5["/v1/gateway"]
        R6["/v1/admin"]
    end

    subgraph RUNTIME["LangGraph agent runtime"]
        PL["Planner<br/>(typed plan, JSON mode)"]
        SUP["Routing Supervisor<br/>(deterministic, not an LLM)"]
        SPEC["Domain specialists<br/>architecture · engineering<br/>permitting · SOP"]
        VAL["Reviewer / Validator<br/>grounding + cross-check"]
        GATE["Approval gate<br/>interrupt()"]
        EXEC["Action executor"]
        CKPT[("SQLite checkpointer<br/>thread state")]
    end

    subgraph GW["Model gateway"]
        ROUTER["Router<br/>task · cost · latency"]
        BUDGET["Budget guard<br/>request / tenant / global"]
        CACHE[("Response cache<br/>content-addressed")]
        MOCK["Deterministic<br/>offline provider"]
        PATTERNS["Patterns: independent ·<br/>parallel · sequential ·<br/>collaborative"]
    end

    subgraph RAG["Agentic RAG"]
        BM25["BM25 Okapi"]
        DENSE["Dense vectors"]
        FUSE["RRF + score fusion"]
        ACL["ACL pre-filter<br/>tenant · role · group"]
        CITE["Citation grounding<br/>coverage · faithfulness"]
    end

    subgraph MCP["MCP tool plane"]
        REG["Tool registry<br/>JSON Schema · scopes · risk"]
        SRV["MCP server<br/>JSON-RPC over stdio"]
        TOOLS["code lookup · knowledge search<br/>cost/schedule · permit submit"]
    end

    subgraph STORE["Persistence & connectors"]
        LEDGER[("Usage ledger<br/>tokens · USD")]
        APPR[("Approvals")]
        EVT[("Events / jobs")]
        SP["SharePoint mock"]
        GRAPH["M365 Graph facade"]
    end

    OR(["OpenRouter<br/>11 models · 9 providers"])

    UI --> AUTH
    CLI --> AUTH
    EXT --> AUTH
    AUTH --> MW --> R1 & R2 & R3 & R4 & R5 & R6

    R1 --> PL
    R2 --> GATE
    R3 --> ACL
    R4 --> REG
    R5 --> ROUTER

    PL --> SUP
    SUP --> SPEC
    SUP --> REG
    SUP --> ACL
    SPEC --> VAL
    VAL --> GATE
    GATE --> EXEC
    PL <--> CKPT
    GATE <--> CKPT

    SPEC --> PATTERNS
    PL --> ROUTER
    VAL --> ROUTER
    PATTERNS --> ROUTER
    ROUTER --> BUDGET
    BUDGET --> CACHE
    CACHE --> MOCK
    CACHE --> OR

    ACL --> BM25 & DENSE
    BM25 & DENSE --> FUSE --> CITE
    CITE --> SPEC
    CITE --> VAL

    REG --> SRV --> TOOLS
    TOOLS --> ACL
    EXEC --> TOOLS
    EXEC --> SP
    SP --> GRAPH

    BUDGET -.-> LEDGER
    GATE -.-> APPR
    EXEC -.-> EVT

    classDef gw fill:#0f3d3a,stroke:#5eead4,color:#e6edf7
    classDef rt fill:#132a47,stroke:#7dd3fc,color:#e6edf7
    classDef rag fill:#2b1f45,stroke:#c4b5fd,color:#e6edf7
    classDef mcp fill:#3d2a12,stroke:#fbbf24,color:#e6edf7
    classDef st fill:#1f2937,stroke:#9ca3af,color:#e6edf7
    class ROUTER,BUDGET,CACHE,MOCK,PATTERNS gw
    class PL,SUP,SPEC,VAL,GATE,EXEC,CKPT rt
    class BM25,DENSE,FUSE,ACL,CITE rag
    class REG,SRV,TOOLS mcp
    class LEDGER,APPR,EVT,SP,GRAPH st
```

---

## 2. LangGraph workflow (with the HITL interrupt)

```mermaid
stateDiagram-v2
    [*] --> intake
    intake --> planner
    planner --> supervisor

    state "supervisor (deterministic dispatcher)" as supervisor
    supervisor --> retrieve : step needs evidence
    supervisor --> tools : step needs MCP tools
    supervisor --> specialist : ready to answer
    supervisor --> validator : plan exhausted

    retrieve --> supervisor
    tools --> supervisor
    specialist --> supervisor : plan cursor++

    validator --> finalize : no action proposed
    validator --> propose_action : action proposed

    propose_action --> execute_action : below HITL threshold<br/>(auto-approved by policy)
    propose_action --> approval_gate : at/above threshold

    state "approval_gate — interrupt()<br/>run suspends, state checkpointed" as approval_gate
    approval_gate --> execute_action : approve / edit
    approval_gate --> finalize : reject

    execute_action --> finalize
    finalize --> [*]

    note right of approval_gate
        Proposal and interrupt are separate
        nodes: a resumed node re-executes
        from the top, so a combined node
        would duplicate the approval row.
    end note
```

---

## 3. Cost governance

```mermaid
flowchart LR
    REQ["LLM request"] --> CLAMP["Clamp output tokens<br/>to hard cap"]
    CLAMP --> EST["Estimate prompt tokens"]
    EST --> ROUTE["Route<br/>constraints applied first"]

    ROUTE --> CH{"Cache hit?"}
    CH -->|yes| FREE1["source=cache<br/>billable $0.00"]
    CH -->|no| MM{"MOCK_LLM?"}
    MM -->|true| FREE2["Deterministic provider<br/>billable $0.00"]
    MM -->|false| G1{"Worst case ≤<br/>per-request cap?"}

    G1 -->|no| DENY["402 budget_exceeded<br/>nothing sent upstream"]
    G1 -->|yes| G2{"Tenant spend +<br/>worst case ≤ tenant cap?"}
    G2 -->|no| DENY
    G2 -->|yes| G3{"Global spend +<br/>worst case ≤ $1.00?"}
    G3 -->|no| DENY
    G3 -->|yes| CALL["OpenRouter call"]

    CALL --> EMPTY{"Content empty?"}
    EMPTY -->|yes| FAILOVER["Retryable error →<br/>next model in chain"]
    EMPTY -->|no| STORE["Cache + ledger<br/>billable + shadow USD"]
    FAILOVER --> ROUTE

    FREE1 --> LEDGER[("Usage ledger")]
    FREE2 --> LEDGER
    STORE --> LEDGER

    classDef deny fill:#3b1218,stroke:#fb7185,color:#ffe4e6
    classDef free fill:#0f3d3a,stroke:#5eead4,color:#e6edf7
    class DENY deny
    class FREE1,FREE2 free
```

---

## 4. Hybrid retrieval with ACL pre-filtering

```mermaid
flowchart TB
    Q["Query + Principal<br/>(tenant · role · groups)"] --> ACL["ACL evaluation<br/>deny by default"]
    ACL --> VIS["Visible chunk set"]
    ACL -.->|excluded| BLOCKED["acl_filtered_chunks<br/>(reported, not hidden)"]

    VIS --> L["BM25 Okapi<br/>exact identifiers:<br/>ASCE 7-22, Table 12.2-1"]
    VIS --> D["Dense similarity<br/>morphology:<br/>setback ≈ setbacks"]

    L --> RL["lexical ranks + scores"]
    D --> RD["dense ranks + scores"]

    RL --> F["Fusion<br/>0.60·RRF + 0.40·normalised"]
    RD --> F

    F --> TOPK["Top-k hits"]
    TOPK --> CITES["Citations<br/>doc · section · version · excerpt"]
    CITES --> ANS["Specialist answer<br/>with [n] markers"]
    ANS --> GR["Grounding validation"]
    GR --> COV["coverage: cited claims / all claims"]
    GR --> FAITH["faithfulness: claim words<br/>present in cited excerpt"]
    COV --> VERDICT{"grounded?"}
    FAITH --> VERDICT
    VERDICT -->|no| WARN["Grounding warning<br/>appended to the answer"]
    VERDICT -->|yes| OUT["Answer released"]

    classDef block fill:#3b1218,stroke:#fb7185,color:#ffe4e6
    class BLOCKED,WARN block
```

---

## 5. Tenant and permission isolation

```mermaid
flowchart TB
    subgraph T1["Tenant: acme-engineering"]
        L["eng-lead<br/>eng-all, eng-structural,<br/>eng-leadership, sop-authors"]
        E["engineer<br/>eng-all, eng-structural"]
        C["contractor<br/>eng-all"]
    end
    subgraph T2["Tenant: globex-construction"]
        P["permitting_officer<br/>gx-permitting, gx-field"]
    end

    subgraph DOCS["Corpus — 10 documents, 58 chunks"]
        D1["ARCH-001 · internal<br/>eng-all, eng-structural"]
        D2["ARCH-002 · internal<br/>eng-all"]
        D3["ENG-014 · confidential<br/>eng-structural"]
        D4["ENG-021 · internal<br/>eng-all, eng-structural"]
        D5["ENG-030 · RESTRICTED<br/>eng-leadership"]
        D6["SOP-014 · internal<br/>sop-authors, eng-leadership"]
        D7["SOP-022 · internal<br/>eng-all, sop-authors"]
        D8["PERM-101 · internal<br/>gx-permitting"]
        D9["PERM-115 · internal<br/>gx-permitting, gx-field"]
        D10["SOP-GX-007 · internal<br/>gx-field"]
    end

    L --> D1 & D2 & D3 & D4 & D5 & D6 & D7
    E --> D1 & D2 & D3 & D4 & D7
    C --> D1 & D2 & D4 & D7
    P --> D8 & D9 & D10

    C -.->|"blocked"| D5
    E -.->|"blocked"| D5
    L -.->|"blocked (cross-tenant)"| D8
    P -.->|"blocked (cross-tenant)"| D1

    classDef restricted fill:#3b1218,stroke:#fb7185,color:#ffe4e6
    class D5 restricted
```

Measured visibility for the query *"lateral system drift limit"*:

| Principal | Visible chunks | Blocked by ACL |
| --- | --- | --- |
| eng-lead | 41 | 17 |
| engineer | 30 | 28 |
| contractor | 22 | 36 |
| permitting_officer (other tenant) | 17 | 41 |

---

## 6. MCP tool plane — one registry, two transports

```mermaid
sequenceDiagram
    participant A as Agent node
    participant C as ToolClient
    participant S as MCP server<br/>(subprocess)
    participant R as ToolRegistry
    participant H as Tool handler

    rect rgba(94,234,212,0.08)
    note over A,H: in-process transport — microseconds
    A->>C: call(tool, args, principal)
    C->>R: authorize → validate → dispatch
    R->>H: handler(args, ToolContext)
    H-->>A: ToolResult
    end

    rect rgba(125,211,252,0.08)
    note over A,H: mcp-stdio transport — real JSON-RPC
    A->>C: call(..., transport="mcp-stdio")
    C->>S: spawn, env NEXUS_API_KEY
    C->>S: initialize
    S->>R: resolve principal from API key
    C->>S: tools/list
    S-->>C: only tools this principal may invoke
    C->>S: tools/call
    S->>R: authorize → validate → dispatch
    R->>H: handler(args, ToolContext)
    H-->>S: payload
    S-->>C: CallToolResult (structured)
    C-->>A: ToolResult (identical shape)
    end

    note over R: Both paths share the registry,<br/>so validation, scopes and risk<br/>tiers cannot diverge.
```
