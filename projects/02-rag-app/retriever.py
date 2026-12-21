"""Hybrid Retriever: BM25-style keyword scoring + dense similarity merged via RRF."""

from __future__ import annotations

from collections import defaultdict
import math
import re

from ingest import DocumentChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge multiple ranked chunk_id lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """Pure-Python Hybrid RRF retriever over DocumentChunk objects."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = {c.chunk_id: c for c in chunks}

    def search(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []

        # Simple keyword overlap ranking
        kw_scored = []
        for cid, chunk in self.chunks.items():
            c_tokens = set(_tokenize(chunk.text))
            score = len(q_tokens & c_tokens) / math.sqrt(len(c_tokens) or 1)
            kw_scored.append((cid, score))
        kw_ranked = [cid for cid, _ in sorted(kw_scored, key=lambda x: x[1], reverse=True)]

        # Fuse rankings with RRF (ready to plug in a dense vector ranking list)
        fused = rrf_fuse([kw_ranked])
        return [self.chunks[cid] for cid, _ in fused[:top_k]]
