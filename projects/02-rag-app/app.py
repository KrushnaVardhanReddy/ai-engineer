"""FastAPI serving layer for Project 2: End-to-End RAG Application."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ingest import chunk_text
from retriever import HybridRetriever

app = FastAPI(title="AI Engineer RAG App", version="0.1.0")

# Seed with sample knowledge base
_SAMPLE_DOCS = chunk_text(
    "PaperPilot provides layout-aware PDF parsing for RAG pipelines. "
    "Hybrid search combines BM25 keyword matching with dense embeddings using Reciprocal Rank Fusion (RRF).",
    doc_id="rag_guide",
)
_RETRIEVER = HybridRetriever(_SAMPLE_DOCS)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 2


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query")
def query_rag(req: QueryRequest) -> dict:
    hits = _RETRIEVER.search(req.question, top_k=req.top_k)
    citations = [h.chunk_id for h in hits]
    context = "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)
    return {
        "question": req.question,
        "citations": citations,
        "context": context,
        "answer": f"Based on {', '.join(citations)}: {hits[0].text}" if hits else "I don't know based on the provided context.",
    }
