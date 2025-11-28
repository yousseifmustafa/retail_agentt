import os
import glob
from rank_bm25 import BM25Okapi


def clean_query(q):
    q = q.lower()
    q = q.replace("return window", "return policy")
    q = q.replace("beverages", "beverage")
    return q


class LocalRetriever:
    def __init__(self, docs_path: str = "docs"):
        """
        Initialize the retriever by loading docs and building the index.
        """
        self.docs_path = docs_path
        self.chunks = []      
        self.chunk_meta = []  
        self.bm25 = None
        
        self._load_and_chunk_docs()
        self._build_index()

    def _load_and_chunk_docs(self):
        """Reads all .md files in docs/ and splits them into chunks."""
        # Get all markdown files
        files = glob.glob(os.path.join(self.docs_path, "*.md"))
        
        for filepath in files:
            filename = os.path.basename(filepath)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Simple chunking strategy: Split by double newlines (paragraphs)
            raw_chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
            
            for i, chunk in enumerate(raw_chunks):
                self.chunks.append(chunk)
                self.chunk_meta.append({
                    "source": filename,
                    "chunk_id": f"{filename.replace('.md', '')}::chunk{i}"
                })

    def _build_index(self):
        """Builds the BM25 index from the chunks."""
        if not self.chunks:
            print("Warning: No documents found to index!")
            return
                    
        tokenized_corpus = [chunk.lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)


    def search(self, query: str, k: int = 3):
        if not self.bm25:
            return []

        # Assuming FILE_KEYWORD_MAP is accessible (e.g., self.file_keyword_map)
        FILE_KEYWORD_MAP = {
            "policy": "product_policy.md",
            "return": "product_policy.md",
            "returns": "product_policy.md",
            
            "summer": "marketing_calendar.md",
            "winter": "marketing_calendar.md",
            "calendar": "marketing_calendar.md",
            
            "aov": "kpi_definitions.md",
            "margin": "kpi_definitions.md",
            "kpi": "kpi_definitions.md",
            
            "category": "catalog.md",
            "beverages": "catalog.md",
            "dairy": "catalog.md",
            "confections": "catalog.md",
        }

        query = clean_query(query)
        tokenized_query = set(query.lower().split()) # نستخدم set عشان السرعة

        target_files = set()
        for token in tokenized_query:
            if token in FILE_KEYWORD_MAP:
                target_files.add(FILE_KEYWORD_MAP[token])
        
        target_files = list(target_files)

        if target_files:
            
            search_indices = [
                i for i, meta in enumerate(self.chunk_meta) 
                if meta["source"] in target_files
            ]
            
            if not search_indices:
                return []
                
            search_chunks = [self.chunks[i] for i in search_indices]
            
            tokenized_corpus_for_search = [chunk.lower().split() for chunk in search_chunks]
            temp_bm25 = BM25Okapi(tokenized_corpus_for_search)
            
            scores = temp_bm25.get_scores(tokenized_query)
            
        else:
            scores = self.bm25.get_scores(tokenized_query)
            search_indices = list(range(len(self.chunks))) # كل الـ indices الأصلية

        
        top_n_scores = sorted(zip(scores, range(len(scores))), reverse=True)
        final_top_indices = [search_indices[idx] for score, idx in top_n_scores][:k]

        results = []
        for i, original_idx in enumerate(final_top_indices):
            score = top_n_scores[i][0]
            

            results.append({
                "text": self.chunks[original_idx],
                "source": self.chunk_meta[original_idx]["source"],
                "chunk_id": self.chunk_meta[original_idx]["chunk_id"],
                "score": float(score)
            })
            
        return results

# Test block (Runs only if you run this file directly)
if __name__ == "__main__":
    retriever = LocalRetriever(docs_path="docs")
    results = retriever.search("What is the return policy for beverages?", k=2)
    for res in results:
        print(f"[{res['score']:.2f}] {res['chunk_id']}\n{res['text']}\n")