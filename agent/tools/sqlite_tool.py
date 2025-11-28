# sqlite_tool.py
import sqlite3
import pandas as pd
import re

class SQLiteTool:
    """
    Secure read-only SQLite executor used by the SQL node in the agent.
    - Cleans LLM SQL output
    - Allows SELECT statements only
    - Blocks multi-statements and SQL injection
    - Returns results as list[dict]
    """

    def __init__(self, db_path: str = "data/northwind.sqlite"):
        self.db_path = db_path

    def _clean_query(self, query: str) -> str:
        """
        Normalize SQL coming from LLM:
        - Remove ``` blocks (any case)
        - Strip whitespace
        - Remove trailing semicolon
        """
        # Remove fenced code blocks: ```sql, ```SQL, ``` (any case)
        query = re.sub(r"^\s*```[a-zA-Z]*\s*", "", query)
        query = re.sub(r"\s*```\s*$", "", query)

        query = query.strip()

        # Remove trailing semicolon (LLMs love adding it)
        if query.endswith(";"):
            query = query[:-1].strip()

        return query

    def _is_safe(self, query: str) -> bool:
        """
       CONSTRAINT: 
            You MUST generate a simple SELECT query.
            NO JOIN unless explicitly necessary.
            NO comments.
            NO window functions.
            NO subqueries unless simple.
            TABLES allowed: orders, products, customers, order_details_extended.
            COLUMNS allowed: OrderDate, Revenue, Quantity, CategoryName, ProductName.
        """
        q = query.lower()

        # Must start with SELECT
        if not q.startswith("select"):
            return False

        # No multiple statements
        if ";" in query:
            return False

        # Block comments
        if "--" in q or "/*" in q or "*/" in q:
            return False

        # Block dangerous keywords
        blacklist = [
            "insert", "update", "delete", "drop", "alter",
            "pragma", "attach", "detach", "replace", "create",
            "union", "intersect", "except"
        ]
        if any(kw in q for kw in blacklist):
            return False

        return True

    def execute_sql(self, query: str):
        """
        Executes a sanitized and validated SELECT query.
        Returns:
            { "result": [ {col: val}, ... ] }
        or
            { "error": "message" }
        """
        clean = self._clean_query(query)

        if not self._is_safe(clean):
            return {"error": "Unsafe or unsupported SQL. Only simple SELECT queries are allowed."}

        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(clean, conn)

                # Normalize None → null for JSON consistency
                result = df.where(pd.notnull(df), None).to_dict(orient="records")

                return {"result": result}

        except Exception as e:
            return {"error": str(e)}

    def get_schema(self):
        """
        Structured schema: { "tables": [...], "columns": {table: [col,...]} }
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
                existing = [r[0] for r in cursor.fetchall()]

                out = {"tables": [], "columns": {}}
                for tab in existing:
                    cursor.execute(f"PRAGMA table_info('{tab}')")
                    cols = cursor.fetchall()
                    col_names = [c[1] for c in cols]
                    out["tables"].append(tab)
                    out["columns"][tab] = col_names

                return out
        except Exception as e:
            return {"error": str(e)}

    
    
    
# Test block (Runs only if you run this file directly)
if __name__ == "__main__":
    tool = SQLiteTool()
    print("Schema:")
    print(tool.get_schema())

    print("\nTest Query:")
    sql = "SELECT ProductName, UnitPrice FROM products ORDER BY UnitPrice DESC LIMIT 1"
    print(tool.execute_sql(sql))
