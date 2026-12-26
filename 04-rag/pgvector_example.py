"""Postgres + pgvector schema, HNSW index, and tenant-filtered cosine search.

Runs a local dry-run simulation by default (no live Postgres required):
    python3 04-rag/pgvector_example.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(3) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_hnsw_cosine
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
""".strip()

SEARCH_SQL = """
SELECT id, doc_id, content, 1 - (embedding <=> %s::vector) AS cosine_similarity
FROM document_chunks
WHERE tenant_id = %s
ORDER BY embedding <=> %s::vector
LIMIT %s;
""".strip()


@dataclass(frozen=True)
class ChunkRow:
    id: int
    tenant_id: str
    doc_id: str
    content: str
    embedding: tuple[float, float, float]


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def simulate_tenant_search(
    rows: list[ChunkRow],
    tenant_id: str,
    query_vec: tuple[float, float, float],
    top_k: int = 2,
) -> list[tuple[ChunkRow, float]]:
    """Mirror the WHERE tenant_id = ... ORDER BY embedding <=> query LIMIT k query."""
    filtered = [r for r in rows if r.tenant_id == tenant_id]
    scored = [(r, cosine_similarity(r.embedding, query_vec)) for r in filtered]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def main() -> None:
    print("=== DDL ===")
    print(SCHEMA_SQL)
    print("\n=== Parameterized Query ===")
    print(SEARCH_SQL)

    sample_rows = [
        ChunkRow(1, "acme", "doc-1", "Rotate API keys every 90 days.", (0.9, 0.1, 0.0)),
        ChunkRow(2, "acme", "doc-2", "Enable MFA for all admins.", (0.7, 0.7, 0.0)),
        ChunkRow(3, "globex", "doc-3", "Confidential Globex pricing.", (0.95, 0.05, 0.0)),
    ]
    results = simulate_tenant_search(sample_rows, tenant_id="acme", query_vec=(1.0, 0.0, 0.0))
    print("\n=== Dry-Run Results (tenant='acme') ===")
    for row, score in results:
        print(f"  doc={row.doc_id} score={score:.3f} content={row.content!r}")


if __name__ == "__main__":
    main()
