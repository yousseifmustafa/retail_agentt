# graph_hybrid.py  (corrected version)
import json
import datetime
import uuid
import re
import traceback
from typing import List, Dict, Any, TypedDict, Union, Optional
from concurrent.futures import ThreadPoolExecutor
from langgraph.graph import StateGraph, END
from agent.dspy_signatures import Router, SQLGenerator, Synthesizer, Planner, QueryRewriter
from agent.rag.retrieval import LocalRetriever
from agent.tools.sqlite_tool import SQLiteTool

# Agent State TypedDict 
class AgentState(TypedDict, total=False):
    question: str
    expanded_query: str
    format_hint: str
    router_decision: str
    plan: str
    sql_query: str
    sql_results: List[Dict]
    sql_error: Optional[str]
    retrieved_docs: List[Dict]
    final_answer: Any                # typed answer (matches format_hint)
    final_contract: Dict[str, Any]   # full output contract (id, final_answer, sql, ...)
    citations: List[str]
    iterations: int
    trace_log: List[Dict]


#  Config 
MAX_RETRIES = 2


#  Helpers 
def _safe_get(result, key, default=None):
    """Return attribute or dict key safely."""
    if result is None:
        return default
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)

def _normalize_name(n: str) -> str:
    return re.sub(r'[^a-z0-9]', '', n.lower())

#  Nodes 
def router_node(state: AgentState):
  """Choose The Right Path (use compiled router shim if available)"""
  try:
    from agent.compiled_router import CompiledRouter
    compiled = CompiledRouter()
    pred = compiled(state['question'])
    classification = getattr(pred, "classification", None)

    if classification:
      decision = str(classification).lower()
      if "hybrid" in decision:
        decision = "hybrid"
      elif "sql" in decision:
        decision = "sql"
      else:
        decision = "rag"

      trace = {"event": "routing", "decision": decision, "source": "compiled_router"}
      return {"router_decision": decision, "iterations": 0, "trace_log": [trace]}

  except Exception:
    # fallback to DSPy Router
    pass

  # Fallback: use DSPy Router (original)
  try:
    router = Router()
    result = router(question=state['question'])
    classification = getattr(result, "classification", None) or getattr(result, "label", None) or ""
  except Exception:
    classification = ""

  decision = str(classification).lower()
  if "hybrid" in decision:
    decision = "hybrid"
  elif "sql" in decision:
    decision = "sql"
  else:
    # default heuristic if DSPy didn't return a clear label
    ql = state['question'].lower()
    if any(k in ql for k in ["policy", "return", "definition", "calendar"]):
      decision = "rag"
    elif any(k in ql for k in ["sum(", "count(", "avg(", "revenue", "top", "quantity"]):
      decision = "sql"
    else:
      decision = "hybrid"

  trace = {"event": "routing", "decision": decision, "source": "dspy_router"}
  return {"router_decision": decision, "iterations": 0, "trace_log": [trace]}

def query_expansion_node(state: AgentState):
    """Expand query for multi-query retrieval (defensive)."""
    try:
        rewriter = QueryRewriter()
        result = rewriter(question=state['question'])
        expanded = _safe_get(result, "search_query", None) or _safe_get(result, "expanded_query", None)
    except Exception:
        expanded = None

    trace_entry = {"event": "query_expansion", "rewritten": expanded}
    return {"expanded_query": expanded, "trace_log": state.get("trace_log", []) + [trace_entry]}

def planner_node(state: AgentState):
    """Extract constraints/entities for SQL planning (no-op for RAG-only)."""
    if state.get('router_decision') == 'rag':
        # RAG-only path: planner not required
        return {"plan": None, "trace_log": state.get("trace_log", []) + [{"event": "planning", "plan": None}]}

    try:
        planner = Planner()
        result = planner(question=state['question'])
        constraints = _safe_get(result, "constraints", None) or _safe_get(result, "plan", None)
    except Exception:
        constraints = None

    return {"plan": constraints, "trace_log": state.get("trace_log", []) + [{"event": "planning", "plan": constraints}]}

def rag_node(state: AgentState):
    """Parallel multi-query retrieval; deduplicate results and preserve chunk ids."""
    retriever = LocalRetriever()
    queries = [state['question']]
    if state.get('expanded_query'):
        queries.append(state['expanded_query'])
    
    # Create parallel Execution
    all_results = []
    with ThreadPoolExecutor() as executor:
        future_results = executor.map(lambda q: retriever.search(q, k=3), queries)
        for docs in future_results:
            if docs:
                all_results.extend(docs)

    # Check on Duplications
    seen = set()
    unique = []
    for d in all_results:
        cid = d.get("chunk_id") or d.get("id") or None
        if cid is None:
            cid = f"doc_auto_{_normalize_name(d.get('text',''))[:30]}_{len(seen)}"
            d["chunk_id"] = cid
        if cid not in seen:
            seen.add(cid)
            unique.append(d)

    sources = [r['chunk_id'] for r in unique]
    trace = {
        "event": "retrieval",
        "method": "parallel_multi_query",
        "queries_count": len(queries),
        "docs_found": len(unique)
    }
    return {"retrieved_docs": unique, "citations": sources, "trace_log": state.get("trace_log", []) + [trace]}


def sql_generator_node(state: AgentState):
    tool = SQLiteTool()
    
    # Get database schema safely
    try:
        schema = tool.get_schema() or {}
    except:
        schema = {}

    # Build prompt for LLM
    context = []
    context.append(f"Question: {state.get('question','')}")
    if state.get("plan"):
        context.append(f"Constraints: {state['plan']}")
    if state.get("sql_error"):
        context.append(f"PREVIOUS ERROR: {state['sql_error']}. FIX THE QUERY.")

    prompt = "\n".join(context)

    try:
        generator = SQLGenerator()
        result = generator(question=prompt, db_schema=schema)

        # Extract sql_query or fallback
        query = (
            _safe_get(result, "sql_query")
            or _safe_get(result, "query")
            or ""
        )

        #  BASIC FIXES 
        for wrong in ["BETWEWSEN", "BETWEEN-", "BETWEWS", "BETWEEEN", "BETWEWEN"]:
            query = query.replace(wrong, "BETWEEN")

        # Remove invalid columns or tables
        query = query.replace("orders.date", "orders.OrderDate")
        query = query.replace("OrderDetails", "order_items")
        query = query.replace("order_details", "order_items")
        query = query.replace("OrderDetailsExtended", "order_items")

        #  AUTO-JOIN LOGIC 
        # If CategoryName appears → force correct joins
        if "CategoryName" in query or "categories." in query:
            if "JOIN order_items" not in query and "order_items" in schema.get("tables", []):
                query = query.replace(
                    "FROM orders",
                    "FROM orders JOIN order_items ON orders.OrderID = order_items.OrderID"
                )

            # products join
            if "JOIN products" not in query:
                if "WHERE" in query:
                    query = query.replace(
                        "WHERE",
                        "JOIN products ON order_items.ProductID = products.ProductID\nWHERE"
                    )

            # categories join
            if "JOIN categories" not in query:
                query = query.replace(
                    "WHERE",
                    "JOIN categories ON products.CategoryID = categories.CategoryID\nWHERE"
                )

        # If BETWEEN exists but doesn't reference orders.OrderDate → fix it
        if "BETWEEN" in query and "OrderDate" not in query:
            query = query.replace(
                "WHERE",
                "WHERE orders.OrderDate BETWEEN"
            )

        # Final cleanup
        query = query.strip()

    except Exception as e:
        return {
            "sql_query": "",
            "sql_error": "sql_generation_failed: " + str(e)
        }

    return {
        "sql_query": query,
        "sql_error": None
    }


def sql_executor_node(state: AgentState):
    """Execute SQL and capture results and errors; increment iterations when we execute."""
    tool = SQLiteTool()
    sql = state.get("sql_query", "")
    if not sql:
        return {
            "sql_results": [],
            "sql_error": "empty_sql",
            "citations": state.get("citations", []),
            "trace_log": state.get("trace_log", []) + [{"event": "execution", "status": "skipped_empty_sql"}],
            "iterations": state.get("iterations", 0)
        }

    try:
        response = tool.execute_sql(sql)
    except Exception as e:
        tb = traceback.format_exc()
        return {
            "sql_results": [],
            "sql_error": f"execution_exception: {str(e)}",
            "citations": state.get("citations", []),
            "trace_log": state.get("trace_log", []) + [{"event": "execution", "status": "error", "error": str(e), "traceback": tb}],
            "iterations": state.get("iterations", 0) + 1
        }

    error = response.get("error")
    results = response.get("result", [])
    # Determine used tables by comparing against schema table names
    try:
        schema = tool.get_schema() or {}
        schema_tables = schema.get("tables", []) if isinstance(schema, dict) else schema
        normalized_schema = { _normalize_name(t): t for t in schema_tables }
        found_tables = []
        lower_sql = sql.lower()
        for norm, orig in normalized_schema.items():
            if norm and norm in _normalize_name(lower_sql):
                found_tables.append(orig)
    except Exception:
        found_tables = []

    trace_event = {"event": "execution", "status": "success" if not error else "error", "rows": len(results)}
    return {
        "sql_results": results,
        "sql_error": error,
        "citations": list(set(state.get("citations", []) + found_tables)),
        "trace_log": state.get("trace_log", []) + [trace_event],
        "iterations": state.get("iterations", 0) + 1
    }


def sql_generator_node(state: AgentState):
    """
    Convert a natural language question into a SQLite query.
    """
    tool = SQLiteTool()
    schema = tool.get_schema()
    
    context_parts = [f"Question: {state['question']}"]
    if state.get("plan"):
        context_parts.append(f"Constraints: {state['plan']}")
    
    if state.get("retrieved_docs"):
        snippets = [d['text'] for d in state['retrieved_docs']]
        context_parts.append(f"Context from Docs: {' '.join(snippets)}")
    
    if state.get("sql_error"):
        context_parts.append(f"\nPREVIOUS ERROR: {state['sql_error']}. FIX IT.")
    
    full_prompt = "\n".join(context_parts)
    
    generator = SQLGenerator()
    result = generator(question=full_prompt, db_schema=schema)
    query = result.sql_query
    return {
        "sql_query": query, 
        "iterations": state.get("iterations", 0) + 1,
        "trace_log": state.get("trace_log", []) + [{"event": "sql_generation", "query": query}]
    }



def validator_node(state: AgentState):
    """
    Validate SQL execution results. Expects keys:
      - sql_results: list
      - sql_error: None or string
      - iterations: int

    Returns a dict of updates which will be merged into state.
    """
    sql_results = state.get("sql_results")
    sql_error = state.get("sql_error")

    # If there was an SQL error, request a retry (if iterations < MAX_RETRIES)
    if sql_error:
        needs_retry = (state.get("iterations", 0) < MAX_RETRIES)
        return {
            "needs_retry": needs_retry,
            "error_type": "sql_error",
            "trace_log": state.get("trace_log", []) + [{"event": "validation", "status": "sql_error", "sql_error": sql_error}]
        }

    # If sql_results is None => runtime problem
    if sql_results is None:
        return {
            "needs_retry": True,
            "error_type": "runtime",
            "trace_log": state.get("trace_log", []) + [{"event": "validation", "status": "runtime_none"}]
        }

    # If empty results are valid (may be correct) => validated
    return {
        "validated": True,
        "needs_retry": False,
        "trace_log": state.get("trace_log", []) + [{"event": "validation", "status": "validated", "rows": len(sql_results)}]
    }


def synthesizer_node(state: AgentState):
    """Produce the final contract (Output Contract)."""
    synth = Synthesizer()
    docs = state.get("retrieved_docs", [])
    context_text = "\n".join([f"- {d.get('text','')}" for d in docs]) if docs else ""
    sql_query = state.get("sql_query", "") if state.get("router_decision") != "rag" else ""

    try:
        result = synth(
            question=state.get("question", ""),
            sql_results=state.get("sql_results", []),
            retrieved_context=context_text,
            format_hint=state.get("format_hint", ""),
            sql_query=sql_query
        )
    except Exception as e:
        # fallback synthesizer behavior
        result = {
            "answer": "synthesis_failed",
            "confidence": 0.0,
            "explanation": f"synthesizer_exception: {str(e)}"
        }

    answer = _safe_get(result, "answer", _safe_get(result, "final_answer", ""))
    explanation = _safe_get(result, "explanation", "")
    confidence = _safe_get(result, "confidence", 0.0)
    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.0

    # Build citations: combine DB table names and doc chunk ids
    all_citations = list(set(state.get("citations", [])))
    if docs:
        doc_cits = [d.get("chunk_id") or d.get("id") for d in docs if d.get("chunk_id") or d.get("id")]
        all_citations = list(set(all_citations + doc_cits))

    final_contract = {
        "id": str(uuid.uuid4()),
        "final_answer": answer,
        "sql": sql_query or "",
        "confidence": confidence,
        "explanation": (explanation or "")[:1000],  # keep it short
        "citations": all_citations
    }

    trace_entry = {"event": "synthesis", "status": "complete", "contract_id": final_contract["id"]}
    return {
        "final_contract": final_contract,
        "final_answer": final_contract["final_answer"],
        "citations": all_citations,
        "trace_log": state.get("trace_log", []) + [trace_entry]
    }

def logger_node(state: AgentState):
    """Write a replayable trace log and the final contract to disk (agent_trace.jsonl)."""
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "question": state.get("question"),
        "trace": state.get("trace_log", []),
        "final_contract": state.get("final_contract")
    }
    try:
        with open("agent_trace.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except Exception:
        # avoid crashing the graph if logging fails
        pass
    return {}

#  Decision functions for graph routing 
def decide_next_step(state: AgentState):
    dec = state.get('router_decision', 'hybrid')
    if dec == "sql":
        return "planner"
    return "query_expander"

def check_retry(state: AgentState):
    # Retry if there's a sql_error and we haven't exhausted MAX_RETRIES
    if state.get("sql_error") and state.get("iterations", 0) < MAX_RETRIES:
        return "retry"
    return "finalize"

def after_rag_logic(state: AgentState):
    if state.get('router_decision') == 'hybrid':
        return "planner"
    return "synthesizer"


#  Build Graph 
def build_graph():
    workflow = StateGraph(AgentState)

    
    workflow.add_node("router", router_node)
    workflow.add_node("query_expander", query_expansion_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("sql_gen", sql_generator_node)
    workflow.add_node("sql_exec", sql_executor_node)
    workflow.add_node("validator", validator_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("logger", logger_node)

    workflow.set_entry_point("router")

    
    workflow.add_conditional_edges(
        "router",
        decide_next_step,
        {"query_expander": "query_expander", "planner": "planner"}
    )
    workflow.add_edge("query_expander", "rag")

    workflow.add_conditional_edges(
        "rag",
        after_rag_logic,
        {"planner": "planner", "synthesizer": "synthesizer"}
    )

    workflow.add_edge("planner", "sql_gen")
    workflow.add_edge("sql_gen", "sql_exec")
    workflow.add_edge("sql_exec", "validator")

    workflow.add_conditional_edges(
        "validator",
        check_retry,
        {"retry": "sql_gen", "finalize": "synthesizer"}
    )

    workflow.add_edge("synthesizer", "logger")
    workflow.add_edge("logger", END)

    return workflow.compile()



# Test block (Runs only if you run this file directly)
if __name__ == "__main__":
    app = build_graph()
    print("Compiled graph_hybrid successfully.")
