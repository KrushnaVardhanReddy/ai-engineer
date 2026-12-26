# Module 04: RAG (Retrieval-Augmented Generation) & Basic Evals

**Duration:** 25 Days (Days 21–45 · Dec 25, 2026 – Jan 18, 2027)  
**Goal:** Build an end-to-end RAG pipeline—chunking, hybrid search (dense embeddings + BM25 + RRF), citation-grounded answers, and automated RAG evaluation—forming the backbone of **Project 2** (`projects/02-rag-app/`).

---

## What
Retrieval-Augmented Generation: splitting documents into overlapping chunks, retrieving via **Hybrid Search** (dense embeddings + sparse BM25 merged with **Reciprocal Rank Fusion**), optional cross-encoder reranking, and evaluating retrieval (`Recall@K`, `MRR`, `NDCG@K`) separately from generation (`Faithfulness`, `Answer Relevance`).

## Why
Chunking is the quality ceiling of RAG: too small loses context, too large dilutes similarity. Dense embeddings miss exact error codes/SKUs (`ERR_4092`), while BM25 misses semantic synonyms—combining both with RRF fixes both failure modes and grounds answers in verifiable citations.

## How
```python
# Reciprocal Rank Fusion (RRF) merges incompatible score scales cleanly
def rrf_score(ranks: list[int], k: int = 60) -> float:
    return sum(1.0 / (k + r) for r in ranks)
```
- **Pure Python → LangChain Mapping:**
  - `chunk_text()` → `RecursiveCharacterTextSplitter`
  - `HybridRetriever` → `EnsembleRetriever` (VectorStore + `BM25Retriever`)
  - `answer_query()` → LCEL `Runnable` chain (`retriever | format_docs | prompt | llm`)

## Practical
1. **Simple — Sentence-Aware Chunker (`chunker.py`):** Split documents into `300–800` token chunks with `10–20%` overlap and citation metadata (`chunk_id`, `doc_id`).
   - Run: `python chunker.py`
2. **Intermediate — Hybrid RAG with Citations (`simple_rag.py`):** Index docs with embeddings + BM25, merge via RRF, and generate citation-backed answers (`[doc#c0]`) with `"I don't know"` fallback.
   - Run: `python simple_rag.py`
3. **Complex — RAG Evaluation Suite (`rag_eval.py`):** Measure `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, RAGAS-style Context Precision/Recall, and LLM-as-a-Judge Faithfulness.
   - Run: `python rag_eval.py`
4. **Capstone:** Build `projects/02-rag-app/` (`langchain-paperpilot`, FastAPI + Docker, optional GraphRAG/Neo4j).

---

## Interview Takeaway
> *"I separate retrieval evaluation (`Recall@K`, `MRR`, `NDCG@K`) from generation (`Faithfulness`, `Answer Relevance`), use Hybrid Search (dense + BM25 + RRF) so exact codes and semantics both hit, and enforce citation-grounded prompting."*
