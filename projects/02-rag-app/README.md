# Project 2: End-to-End RAG Application (Primary Interview Anchor)

**Phase:** Days 21–45 (Module 04)  
**Goal:** Build and deploy a production-grade RAG application combining `langchain-paperpilot` for document parsing, a pure-Python Hybrid RRF core + LangChain integration, FastAPI + Docker serving, and automated RAG evaluation.

---

## Architecture & Core Features
- **Document Ingestion:** Layout-aware PDF/document parsing using **`langchain-paperpilot`** (preserving tables and reading order) + sentence-aware chunking with overlap.
- **Hybrid Search & RRF:** Dense embeddings + BM25 keyword search merged via **Reciprocal Rank Fusion (RRF)** + reranking.
- **RBAC / Tenant Metadata Filtering:** Enforce document-level access control and tenant isolation via metadata filters before retrieval/generation.
- **Grounded Generation:** Citation-backed answers (`[doc#chunk]`) with explicit `"I don't know"` fallback when evidence is missing.
- **Serving & Deployment:** **FastAPI** streaming API wrapped in **Docker**.
- **Evaluation:** Retrieval (`Recall@K`, `MRR`, `NDCG@K`) and generation (`Faithfulness`, `Answer Relevance`) metrics.
- *(Optional)* **GraphRAG & Neo4j** extension for multi-hop entity/relationship retrieval, or **`pgvector`** backend for Postgres-native vector + metadata filtering.
