# Module 04: RAG (Retrieval-Augmented Generation) & Basic Evals

**Duration:** 25 Days (Days 21–45 · Dec 25, 2026 – Jan 18, 2027)  
**Goal:** Build an end-to-end Retrieval-Augmented Generation pipeline—from chunking and hybrid search (dense embeddings + BM25) to citation-grounded answers and automated RAG evaluation—forming the backbone of **Project 2** (`projects/02-rag-app/`), your primary interview anchor.

---

## Quick Theory (The 20%)

1. **Chunking Is the Quality Ceiling:**
   - You can't stuff a 100-page manual into every prompt. Splitting documents into chunks (typically `300–800` tokens or ~`400–1200` chars) with **10–20% overlap** prevents facts from being severed at boundaries.
   - Too small → loses surrounding context; too large → dilutes embedding similarity and wastes context tokens.

2. **Hybrid Search (Dense + BM25) & Reciprocal Rank Fusion (RRF):**
   - **Dense embeddings** (`cosine_similarity`) capture semantic meaning (`"forgot login"` ≈ `"reset password"`).
   - **Sparse / BM25** captures exact keywords, error codes (`ERR_4092`), SKUs, and proper nouns that embeddings often blur.
   - **RRF** merges both ranked lists without needing to calibrate incompatible raw score scales:
     ```text
     rrf_score(doc) = sum(1 / (60 + rank))
     ```

3. **Grounded Generation & Citations:**
   - Instruct the LLM to answer **only** from the retrieved chunks, cite chunk IDs (`[runbook#c0]`), and explicitly say `"I don't know based on the provided context"` when evidence is missing.

4. **RAG Evaluation Triad & Ranking/Context Metrics:**
   - Measure retrieval separately from generation:
     - **Retrieval Metrics:** `Recall@K` (coverage of relevant docs), `Precision@K` (fraction of retrieved chunks that are relevant), `MRR` (rank of first relevant hit), and `NDCG@K` (Normalized Discounted Cumulative Gain—rewards placing relevant chunks higher with logarithmic rank decay).
     - **RAGAS Context Metrics:** **Context Precision** (are relevant chunks ranked above irrelevant noise?) and **Context Recall** (are all ground-truth facts present in the retrieved context?).
     - **Generation Metrics:** **Faithfulness (Groundedness)** (every claim supported by context) and **Answer Relevance** (actually answers the question).

5. **Pure Python vs. LangChain Comparison:**
   - This module builds the full RAG loop from scratch in pure Python (`chunk_text`, `HybridRetriever`, `rrf_fuse`) so you understand every detail (tokenization, BM25, cosine similarity, RRF).
   - In production ecosystems like **LangChain**, the same building blocks map directly to framework primitives:
     - `chunk_text(...)` → `RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=..., separators=["\n\n", "\n", ". ", " "])`
     - `HybridRetriever` → `EnsembleRetriever` (combining a vectorstore `VectorStoreRetriever` + `BM25Retriever` via RRF)
     - `answer_query(...)` → LCEL `Runnable` chain (`{"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()`)

6. **Production & Advanced Extensions:**
   - **Layout-aware PDF parsing** (`langchain-paperpilot`) for messy documents (preserving tables and reading order).
   - **FastAPI + Docker** serving for `projects/02-rag-app/`.
   - *(Optional)* **GraphRAG & Neo4j** for multi-hop entity/relationship retrieval.

---

## Real-World Tasks (Simple → Complex)

### Task 1 (Simple): Sentence-Aware Document Chunker (`chunker.py`)
**Real Use Case:** Ingesting engineering runbooks, policies, or PDFs into clean, traceable chunks before embedding.  
**What You're Learning:** Boundary-aware splitting, overlap retention, and attaching citation metadata (`chunk_id`, `doc_id`, offsets).

- **`chunk_text(text: str, doc_id: str, chunk_size: int = 300, overlap: int = 50, source: str = "") -> list[dict]`**
  - **Input:** Multi-paragraph document text, `doc_id="auth_runbook"`, `chunk_size=300`, `overlap=50`.
  - **Rules:** Prefer splitting on paragraph/sentence endings before falling back to whitespace; enforce `0 <= overlap < chunk_size`.
  - **Expected Output:**
    ```python
    [
        {
            "chunk_id": "auth_runbook#c0",
            "doc_id": "auth_runbook",
            "source": "runbooks/auth.md",
            "start_char": 0,
            "end_char": 274,
            "text": "...",
        },
        ...
    ]
    ```
- **Done when:** Running `python chunker.py` splits a sample runbook cleanly with overlapping context and prints chunk metadata.

### Task 2 (Intermediate): Hybrid RAG Pipeline with Citations (`simple_rag.py`)
**Real Use Case:** Answering employee/customer questions over an internal knowledge base using both semantic similarity and exact keyword matching, with verifiable citations.  
**What You're Learning:** Calling `{LLM_BASE_URL}/embeddings` (`@cf/baai/bge-base-en-v1.5`), pure-Python BM25 scoring, Reciprocal Rank Fusion (RRF), and grounded prompting.

- **`HybridRetriever` + `answer_query(query: str, retriever: HybridRetriever, top_k: int = 3, use_llm: bool = True) -> dict`**
  - **Input:** A corpus of knowledge-base docs and a query like `"How do I fix ERR_4092 during SSO login?"`.
  - **Expected Output:**
    ```python
    {
        "query": "How do I fix ERR_4092 during SSO login?",
        "answer": "Rotate the SAML signing certificate in Admin > SSO and clear the session cache [sso_runbook#c0].",
        "citations": ["sso_runbook#c0"],
        "retrieved_chunks": [{"chunk_id": "sso_runbook#c0", "rrf_score": 0.0328, ...}],
    }
    ```
- **Done when:** Running `python simple_rag.py` indexes sample docs, retrieves via Hybrid RRF, and answers with citations (plus cleanly refuses an out-of-scope question).

### Task 3 (Complex): RAG Evaluation Suite (`rag_eval.py`)
**Real Use Case:** Proving to stakeholders (and interviewers) that changing chunk sizes or adding BM25 actually improved retrieval ranking, context coverage, and groundedness.  
**What You're Learning:** Automated `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, RAGAS-style **Context Precision** & **Context Recall**, citation checking, and LLM-as-a-judge faithfulness scoring.

- **`evaluate_rag(eval_set: list[dict], top_k: int = 2, live: bool = False) -> dict`**
  - **Input:** A golden evaluation dataset of `{"question", "expected_doc_id", "expected_keywords"}` items.
  - **Expected Output:**
    ```python
    {
        "num_questions": 4,
        "recall_at_k": 1.0,
        "precision_at_k": 0.625,
        "mrr": 1.0,
        "ndcg_at_k": 0.807,
        "context_precision": 1.0,
        "context_recall": 1.0,
        "per_question": [...],
    }
    ```
- **Done when:** Running `python rag_eval.py` prints deterministic retrieval & context metrics (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, `Context Precision`, `Context Recall`), and `python rag_eval.py --live` also runs live embeddings, grounded generation, and LLM-as-a-judge faithfulness scores.

---

## Pitfalls & Important Things to Remember
- **Blaming the LLM for bad retrieval:** 80% of "RAG hallucinations" happen because the right chunk wasn't retrieved in top `K`. Always check `Recall@K` first.
- **Dense-only search on IDs/codes:** Vector embeddings struggle with exact strings like `ERR_4092` or `SKU-8812`. Always pair dense search with BM25/keyword search.
- **Missing citations / refusal prompt:** Without an explicit instruction to refuse when context is insufficient, LLMs will blend training-data guesses with your docs.
- **Chunking without metadata:** If you don't store `doc_id`, `source`, and `chunk_id`, you cannot show citations or debug bad retrievals.

---

## Interview Takeaway
> *"To make RAG reliable in production, I use sentence-aware overlapping chunks with metadata (equivalent to `RecursiveCharacterTextSplitter`), combine dense embeddings and BM25 via Reciprocal Rank Fusion, enforce strict citation-only prompting, and track `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, Context Precision/Recall, and LLM-as-a-judge faithfulness before shipping changes."*
