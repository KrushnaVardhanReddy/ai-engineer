import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import httpx
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunker import chunk_text

DEFAULT_CHAT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
DEFAULT_EMBED_MODEL = "@cf/baai/bge-base-en-v1.5"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

SAMPLE_DOCS = [
    {
        "doc_id": "sso_runbook",
        "source": "runbooks/sso.md",
        "text": (
            "SSO Troubleshooting Guide. Error ERR_4092 during SAML login indicates an expired IdP signing "
            "certificate. Rotate the certificate under Admin > SSO > Certificates and purge the Redis "
            "session cache. Changes propagate across edge nodes within 60 seconds."
        ),
    },
    {
        "doc_id": "billing_policy",
        "source": "policies/billing.md",
        "text": (
            "Refund and Cancellation Policy. Annual Pro subscriptions can be refunded in full within 14 days "
            "of purchase if usage is under 100,000 tokens. After 14 days, cancellations take effect at the "
            "end of the current billing cycle without prorated refunds."
        ),
    },
    {
        "doc_id": "api_limits",
        "source": "docs/rate_limits.md",
        "text": (
            "API Rate Limits. Standard workspaces allow 60 requests per minute on /chat/completions and "
            "120 requests per minute on /embeddings. Exceeding the limit returns HTTP 429 with a Retry-After header."
        ),
    },
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_llm_config() -> tuple[str, str]:
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise ValueError("LLM_BASE_URL and LLM_API_KEY must be set in .env")
    return base_url, api_key


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.RequestError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    reraise=True,
)
def embed_texts_api(texts: list[str], model: str = DEFAULT_EMBED_MODEL, timeout: float = 30.0) -> list[list[float]]:
    """Fetch dense embeddings from an OpenAI-compatible /embeddings endpoint."""
    base_url, api_key = load_llm_config()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            f"{base_url}/embeddings",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "input": texts},
        )
        resp.raise_for_status()
        items = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [item["embedding"] for item in items]


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=8),
    reraise=True,
)
def _chat_completion(messages: list[dict], model: str = DEFAULT_CHAT_MODEL, timeout: float = 30.0) -> str:
    base_url, api_key = load_llm_config()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 300},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def rrf_fuse(dense_order: list[int], sparse_order: list[int], k: int = 60) -> list[tuple[int, float]]:
    """Combine two ranked index lists using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for rank, idx in enumerate(dense_order):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, idx in enumerate(sparse_order):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    """In-memory hybrid retriever combining dense vectors (API or local TF-IDF) + BM25 via RRF."""

    def __init__(self, docs: list[dict], chunk_size: int = 240, overlap: int = 40, use_api_embeddings: bool = True):
        self.chunks: list[dict] = []
        for doc in docs:
            self.chunks.extend(
                chunk_text(
                    doc["text"],
                    doc_id=doc["doc_id"],
                    chunk_size=chunk_size,
                    overlap=overlap,
                    source=doc.get("source", ""),
                )
            )
        if not self.chunks:
            raise ValueError("No chunks generated from documents")

        self.use_api_embeddings = use_api_embeddings
        self._doc_tokens = [_tokenize(c["text"]) for c in self.chunks]
        self._avg_len = sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)

        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            df.update(set(tokens))
        n_docs = len(self._doc_tokens)
        self._idf = {term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        self._vocab = sorted(df.keys())

        if self.use_api_embeddings:
            self._embeddings = embed_texts_api([c["text"] for c in self.chunks])
        else:
            self._embeddings = [self._local_tfidf_vec(tokens) for tokens in self._doc_tokens]

    def _local_tfidf_vec(self, tokens: list[str]) -> list[float]:
        counts = Counter(tokens)
        return [counts[term] * self._idf.get(term, 0.0) for term in self._vocab]

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_terms = _tokenize(query)
        scores: list[float] = []
        for tokens in self._doc_tokens:
            tf = Counter(tokens)
            dl = len(tokens)
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1 - b + b * (dl / self._avg_len))
                score += idf * (freq * (k1 + 1)) / denom
            scores.append(score)
        return scores

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top_k chunks ranked by Hybrid RRF (dense + BM25)."""
        if self.use_api_embeddings:
            q_vec = embed_texts_api([query])[0]
        else:
            q_vec = self._local_tfidf_vec(_tokenize(query))

        dense_scores = [cosine_similarity(q_vec, emb) for emb in self._embeddings]
        bm25 = self._bm25_scores(query)

        dense_order = sorted(range(len(self.chunks)), key=lambda i: dense_scores[i], reverse=True)
        sparse_order = sorted(range(len(self.chunks)), key=lambda i: bm25[i], reverse=True)
        fused = rrf_fuse(dense_order, sparse_order)[:top_k]

        results = []
        for idx, rrf_score in fused:
            item = dict(self.chunks[idx])
            item["rrf_score"] = round(rrf_score, 4)
            item["dense_score"] = round(dense_scores[idx], 4)
            item["bm25_score"] = round(bm25[idx], 4)
            results.append(item)
        return results


def answer_query(
    query: str,
    retriever: HybridRetriever,
    top_k: int = 3,
    use_llm: bool = True,
) -> dict:
    """Retrieve top chunks and generate a grounded answer with [chunk_id] citations."""
    retrieved = retriever.retrieve(query, top_k=top_k)
    context_block = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in retrieved)

    if not use_llm:
        top = retrieved[0]
        return {
            "query": query,
            "answer": f"{top['text']} [{top['chunk_id']}]",
            "citations": [top["chunk_id"]],
            "retrieved_chunks": retrieved,
        }

    messages = [
        {
            "role": "system",
            "content": (
                "Answer ONLY using the provided context chunks. Cite supporting chunk IDs in brackets "
                "like [doc#c0]. If the context does not contain the answer, say: "
                "\"I don't have enough information in the provided context.\""
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {query}",
        },
    ]
    answer = _chat_completion(messages)
    citations = sorted(set(re.findall(r"\[([a-zA-Z0-9_]+#c\d+)\]", answer)))
    return {
        "query": query,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": retrieved,
    }


if __name__ == "__main__":
    # Uses live Cloudflare embeddings + LLM when .env is set; otherwise runs offline deterministic mode
    load_dotenv()
    live = bool(os.getenv("LLM_BASE_URL") and os.getenv("LLM_API_KEY"))

    print(f"Initializing HybridRetriever (live_api={live})...")
    retriever = HybridRetriever(SAMPLE_DOCS, use_api_embeddings=live)

    for q in [
        "How do I fix ERR_4092 during SSO login?",
        "What is the company vacation policy for engineers?",
    ]:
        res = answer_query(q, retriever, top_k=2, use_llm=live)
        print(f"\nQ: {res['query']}")
        print(f"A: {res['answer']}")
        print(f"Citations: {res['citations']}")
