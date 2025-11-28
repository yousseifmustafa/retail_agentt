### Hybrid RAG + SQL Agent — Summary

* The agent uses a Hybrid LangGraph with 8 core nodes: Router → (Expander/RAG or Planner) → SQLGen → SQLExec → Validator → Synthesizer → Logger.

* A repair loop between Validator ↔ SQL Generator automatically fixes malformed SQL up to 2 retries.

* Supports three routing modes: sql, rag, and hybrid, where hybrid uses RAG to extract context then flows into SQL.

* Multi-query retrieval (original + expanded query) runs in parallel with deduplication and chunk-level citations.

🔽 Execution Flowchart 

```mermaid
flowchart TD

    %% =========  START  =========
    Start([🚀 Start]) --> Router{1. Router Decision}

    %% ========= RETRIEVAL ZONE =========
    subgraph Retrieval_Zone [🔍 Text & Retrieval Phase]
        direction TB
        Router -- "RAG / Hybrid" --> Expander[1.5 Query Expander]
        Expander --> RAG[3. Multi-Query RAG]
    end

    %% ========= SQL ZONE =========
    subgraph SQL_Zone [📊 Database Phase]
        direction TB
        Router -- "SQL Only" --> Planner[2. Planner]
        RAG -- "Hybrid → SQL" --> Planner

        Planner --> SQLGen[4. SQL Generator]
        SQLGen --> SQLExec[5. SQL Executor]
        SQLExec --> Validator{6. Validator}

        Validator -- "❌ Retry" --> SQLGen
    end

    %% ========= FINALIZATION =========
    RAG -- "RAG Only → Skip SQL" --> Synth[7. Synthesizer]
    Validator -- "✅ Valid" --> Synth

    Synth --> Logger[8. Logger]
    Logger --> End([🏁 End])

    %% ========= STYLES =========
    style Expander fill:#d4edda,stroke:#28a745,stroke-width:2px
    style RAG fill:#d4edda,stroke:#28a745,stroke-width:2px

    style Planner fill:#cce5ff,stroke:#007bff,stroke-width:2px
    style SQLGen fill:#cce5ff,stroke:#007bff,stroke-width:2px
    style SQLExec fill:#cce5ff,stroke:#007bff,stroke-width:2px

    style Validator fill:#fff3cd,stroke:#ffc107,stroke-width:2px

    style Synth fill:#e2e3e5,stroke:#383d41,stroke-width:2px
    style Logger fill:#e2e3e5,stroke:#383d41,stroke-width:2px


```

### DSPy Optimization

* Optimized module: Router (classification: SQL vs RAG vs Hybrid)
* Technique: BootstrapFewShotWithRandomSearch 25 labeled examples.

| Stage (المرحلة) | Accuracy (الدقة) |
| :--- | :--- |
| Before optimization (قبل التحسين) | 80% |
| After optimization (بعد التحسين) | 100% |

* Delta: +20% routing accuracy, exported into compiled_router.py and router_fewshot_examples.jsonl for deterministic behavior.


📁 Project Structure 

```pgsql
your_project/
├─ agent/
│  ├─ graph_hybrid.py           # LangGraph workflow (≥6 nodes + repair loop)
│  ├─ dspy_signatures.py        # DSPy Signatures / Modules (Router, Planner, SQLGen, Synth)
│  ├─ compiled_router.py        # Deterministic few-shot router shim (optimized)
│  ├─ rag/
│  │  └─ retrieval.py           # Simple TF-IDF / BM25-style retriever wrapper
│  └─ tools/
│     └─ sqlite_tool.py         # Safe SQLite wrapper (schema introspection + SELECT only)
├─ data/
│  └─ northwind.sqlite          # Downloaded demo DB (Northwind-like)
├─ docs/
│  ├─ marketing_calendar.md
│  ├─ kpi_definitions.md
│  ├─ catalog.md
│  └─ product_policy.md
├─ sample_questions_hybrid_eval.jsonl
├─ run_agent_hybrid.py          # CLI entrypoint (JSONL → JSONL)
├─ optimize_router.py           # DSPy optimization script
├─ router_fewshot_examples.jsonl# Few-shot examples used by compiled_router.py
├─ agent_trace.jsonl            # Full trace logs (router → planner → sql → synth)
├─ outputs_hybrid.jsonl         # Example output batch
├─ Dbview_Handler.py            # Helper for inspecting DB views
├─ Optimization_rawdata.py      # Raw labeled data used for router optimization
└─ requirements.txt
```
