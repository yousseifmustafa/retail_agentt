import dspy
import re

# Configure local LM (phi3.5-mini via Ollama)
lm = dspy.LM(
    model="ollama/phi3.5",
    api_base="http://localhost:11434",
    api_key="",
    cache=False
)
dspy.configure(lm=lm)


# 1. ROUTER SIGNATURE
class RouterSignature(dspy.Signature):
    """
    Route question → sql | rag | hybrid

    Rules (spec-accurate):
    - SQL: purely numeric DB questions (SUM, COUNT, AVG, revenue, top products, margin).
    - RAG: answer exists ONLY in docs (policy, return window, definitions, marketing dates).
    - Hybrid: requires BOTH docs constraints + SQL numeric calculation.
    """
    question = dspy.InputField()
    classification = dspy.OutputField(
        desc="One of ['sql','rag','hybrid']"
    )

class Router(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = dspy.Predict(RouterSignature)

    def forward(self, question):
        return self.prog(question=question)


# 2. PLANNER 
class PlannerSignature(dspy.Signature):
    question = dspy.InputField()
    constraints = dspy.OutputField(
        desc="Extract date ranges, KPIs, category/product names, and required JOINs."
    )

class Planner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = dspy.Predict(PlannerSignature)

    def forward(self, question):
        p = self.prog(question=question)
        return p




# 3. SQL GENERATOR 
class GenerateSQLSignature(dspy.Signature):
    """Generate a SAFE SQLite SELECT query.
        RULES:
        - Only SELECT
        - No comments
        - No subqueries unless trivial
        - No window functions
        - Use ONLY 'order_items' (for quantity/price/discount) and 'products' (for category)
        - You MUST use JOINs between 'orders' and 'order_items' to filter by date.
        - Calculate Revenue as: (order_items.UnitPrice * order_items.Quantity * (1 - order_items.Discount))
        - ALWAYS use correct syntax: BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'
        - If filtering by category name, you MUST:
    JOIN products ON order_items.ProductID = products.ProductID
    JOIN categories ON products.CategoryID = categories.CategoryID
    And you MUST reference categories.CategoryName (not CategoryName alone)
    """
    question = dspy.InputField()
    db_schema = dspy.InputField(desc="Full SQLite schema introspection")
    sql_query = dspy.OutputField(desc="Executable SQLite query")

class SQLGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = dspy.Predict(GenerateSQLSignature)

    def forward(self, question, db_schema):
        return self.prog(question=question, db_schema=db_schema)


# 4. SYNTHESIZER SIGNATURE
class SynthesizerSignature(dspy.Signature):
    """
    Synthesize final answer to match format_hint exactly.
    Graph will add citations. Model should NOT generate citations.
    Return ONLY valid JSON. NOTHING else.
    No explanation unless inside "explanation".
    Output:
    - answer: must match format_hint exactly
    - explanation: max 2 sentences
    - confidence: float 0–1
    """
    question = dspy.InputField()
    sql_query = dspy.InputField(optional=True)
    sql_results = dspy.InputField(optional=True)
    retrieved_context = dspy.InputField(optional=True)
    format_hint = dspy.InputField()

    answer = dspy.OutputField()
    explanation = dspy.OutputField()
    confidence = dspy.OutputField()


class Synthesizer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = dspy.Predict(SynthesizerSignature)

    def forward(self, question, sql_results=None, retrieved_context=None, format_hint="text", sql_query=""):
        
        # 1. استدعاء النموذج
        raw = self.prog(
            question=question,
            sql_results=str(sql_results),
            retrieved_context=str(retrieved_context),
            format_hint=format_hint,
            sql_query=sql_query
        )
        
        # 2. استخراج الإجابة وتجهيزها للتنسيق
        text = raw.answer.strip().strip("`").strip()
        final_answer = text

        # 3. تطبيق منطق الـ Formatting (CRITICAL SECTION)

        # Handle number output (int/float)
        if format_hint in ["float", "int", "number"]:
            m = re.findall(r"-?\d+\.?\d*", text)
            if m:
                # تحويل إلى float لضمان الأمان، وبعدين ممكن يتم تحويله لـ int لاحقاً
                final_answer = float(m[0])
            else:
                final_answer = 0.0
                
            if format_hint == "int":
                final_answer = int(final_answer)

        # Handle List or Dictionary output
        elif format_hint in ["json", "list"] or format_hint.startswith('{') or format_hint.startswith('list'):
            try:
                # محاولة تحميل JSON
                if text.startswith('[') or text.startswith('{'):
                     # نستخدم eval هنا لأن الـ LLM بيطلع صيغ Python (مثل {'key': 'value'})
                     final_answer = eval(text)
                
            except:
                # لو فشل التحويل، نرجع النص كما هو (أو نتركه في الـ String)
                # في الـ List fallback، ممكن نقسم بالسطور
                if format_hint == "list" and not isinstance(final_answer, list):
                    final_answer = [x.strip("-• ").strip() for x in text.split("\n") if x.strip()]
                
                pass


        # 4. إرجاع المخرجات المنسقة مع باقي حقول الـ Signature
        return {
            "answer": final_answer,
            "explanation": raw.explanation,
            "confidence": raw.confidence
        }
# 5. QUERY REWRITER SIGNATURE
class QueryRewriterSignature(dspy.Signature):
    """
    Rewrite question → keyword query for RAG.

    MUST output:
      keywords only, no full sentences
      may include filenames:
         product_policy
         marketing_calendar
         kpi_definitions
         catalog
    """
    question = dspy.InputField()
    search_query = dspy.OutputField()


class QueryRewriter(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = dspy.Predict(QueryRewriterSignature)

    def forward(self, question):
        pred = self.prog(question=question)

        # Ensure keyword-only safe output
        cleaned = (
            pred.search_query
            if isinstance(pred.search_query, str)
            else ""
        )
        cleaned = cleaned.replace(",", " ")
        cleaned = cleaned.replace("\n", " ")
        cleaned = " ".join(cleaned.split())

        pred.search_query = cleaned
        return pred
