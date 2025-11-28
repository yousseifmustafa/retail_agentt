# agent/compiled_router.py
import re
from types import SimpleNamespace

class CompiledRouter:
    """Deterministic router with weighted rules."""

    SQL_KEYWORDS = [
        "select", "from", "join", "group by", "order by", "avg", "sum",
        "count", "min", "max", "where", "limit", "top"
    ]

    DOC_KEYWORDS = [
        "policy", "document", "context", "retrieve", "rag", "knowledge", "explain", "definition", "return"
    ]

    INTERPRET_KEYWORDS = [
        "meaning", "define", "summaries", "rewrite", "translate"
    ]

    def __call__(self, question: str):
        q = question.lower()

        # Strong SQL triggers
        if any(kw in q for kw in self.SQL_KEYWORDS):
            decision = "sql"
        # Strong RAG triggers
        elif any(kw in q for kw in self.DOC_KEYWORDS):
            decision = "rag"
        # Interpretation triggers -> treat as hybrid (safe default)
        elif any(kw in q for kw in self.INTERPRET_KEYWORDS):
            decision = "hybrid"
        else:
            sql_score = sum(kw in q for kw in self.SQL_KEYWORDS)
            rag_score = sum(kw in q for kw in self.DOC_KEYWORDS)
            if sql_score > rag_score:
                decision = "sql"
            elif rag_score > sql_score:
                decision = "rag"
            else:
                decision = "hybrid"

        return SimpleNamespace(classification=decision)
