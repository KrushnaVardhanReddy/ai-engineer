import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rag import SAMPLE_DOCS, HybridRetriever, _chat_completion, answer_query

EVAL_SET = [
    {
        "question": "How do I resolve ERR_4092 in SSO?",
        "expected_doc_id": "sso_runbook",
        "expected_keywords": ["certificate", "redis"],
    },
    {
        "question": "Can I get a refund on an annual Pro plan after 10 days?",
        "expected_doc_id": "billing_policy",
        "expected_keywords": ["14 days", "100,000"],
    },
    {
        "question": "What is the /embeddings rate limit per minute?",
        "expected_doc_id": "api_limits",
        "expected_keywords": ["120", "429"],
    },
    {
        "question": "Where are edge node changes propagated after SAML rotation?",
        "expected_doc_id": "sso_runbook",
        "expected_keywords": ["60 seconds"],
    },
]


def judge_faithfulness(question: str, context: str, answer: str) -> dict:
    """Use an LLM-as-a-judge to score groundedness/faithfulness (1-5)."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict RAG evaluator. Given Context, Question, and Answer, return ONLY JSON: "
                '{"score": <int 1-5>, "faithful": <bool>, "reason": "<short string>"}. '
                "Score 5 means every claim in Answer is directly supported by Context."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer: {answer}",
        },
    ]
    raw = _chat_completion(messages)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"score": 0, "faithful": False, "reason": f"Unparseable judge output: {raw[:80]}"}


def compute_precision_at_k(retrieved_docs: list[str], expected_doc: str) -> float:
    """Fraction of top-k retrieved chunks belonging to the expected document."""
    if not retrieved_docs:
        return 0.0
    return sum(1 for d in retrieved_docs if d == expected_doc) / len(retrieved_docs)


def compute_ndcg_at_k(retrieved_docs: list[str], expected_doc: str, total_relevant_chunks: int) -> float:
    """Normalized Discounted Cumulative Gain at k using binary chunk relevance."""
    if not retrieved_docs or total_relevant_chunks <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved_docs, start=1)
        if doc_id == expected_doc
    )
    ideal_hits = min(len(retrieved_docs), total_relevant_chunks)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def compute_context_precision(retrieved_docs: list[str], expected_doc: str) -> float:
    """RAGAS-style Context Precision: average Precision@i over ranks with relevant chunks."""
    relevant_seen = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved_docs, start=1):
        if doc_id == expected_doc:
            relevant_seen += 1
            precision_sum += relevant_seen / rank
    return (precision_sum / relevant_seen) if relevant_seen > 0 else 0.0


def compute_context_recall(retrieved_chunks: list[dict], expected_keywords: list[str]) -> float:
    """RAGAS-style Context Recall: fraction of ground-truth facts present in retrieved context."""
    if not expected_keywords:
        return 1.0
    context_lower = " ".join(c["text"] for c in retrieved_chunks).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in context_lower)
    return hits / len(expected_keywords)


def evaluate_rag(eval_set: list[dict], top_k: int = 2, live: bool = False) -> dict:
    """Evaluate retrieval (Recall@K, Precision@K, MRR, NDCG@K, Context Precision/Recall) and generation."""
    retriever = HybridRetriever(SAMPLE_DOCS, use_api_embeddings=live)
    doc_chunk_counts = Counter(c["doc_id"] for c in retriever.chunks)

    hits = 0
    precision_sum = 0.0
    rr_sum = 0.0
    ndcg_sum = 0.0
    ctx_precision_sum = 0.0
    ctx_recall_sum = 0.0
    per_question: list[dict] = []

    for item in eval_set:
        q = item["question"]
        expected_doc = item["expected_doc_id"]
        res = answer_query(q, retriever, top_k=top_k, use_llm=live)

        retrieved_chunks = res["retrieved_chunks"]
        retrieved_docs = [c["doc_id"] for c in retrieved_chunks]
        hit = expected_doc in retrieved_docs
        rank = retrieved_docs.index(expected_doc) + 1 if hit else 0
        rr = (1.0 / rank) if rank else 0.0

        precision_at_k = compute_precision_at_k(retrieved_docs, expected_doc)
        ndcg_at_k = compute_ndcg_at_k(retrieved_docs, expected_doc, doc_chunk_counts[expected_doc])
        ctx_precision = compute_context_precision(retrieved_docs, expected_doc)
        ctx_recall = compute_context_recall(retrieved_chunks, item["expected_keywords"])

        hits += int(hit)
        precision_sum += precision_at_k
        rr_sum += rr
        ndcg_sum += ndcg_at_k
        ctx_precision_sum += ctx_precision
        ctx_recall_sum += ctx_recall

        answer_lower = res["answer"].lower()
        kw_hits = sum(1 for kw in item["expected_keywords"] if kw.lower() in answer_lower)
        kw_recall = round(kw_hits / len(item["expected_keywords"]), 2)

        row = {
            "question": q,
            "expected_doc_id": expected_doc,
            "retrieved_docs": retrieved_docs,
            "hit_at_k": hit,
            "precision_at_k": round(precision_at_k, 3),
            "reciprocal_rank": round(rr, 3),
            "ndcg_at_k": round(ndcg_at_k, 3),
            "context_precision": round(ctx_precision, 3),
            "context_recall": round(ctx_recall, 3),
            "keyword_recall": kw_recall,
            "citations": res["citations"],
        }

        if live:
            ctx = "\n".join(f"[{c['chunk_id']}] {c['text']}" for c in retrieved_chunks)
            row["faithfulness_judge"] = judge_faithfulness(q, ctx, res["answer"])

        per_question.append(row)

    n = len(eval_set)
    return {
        "mode": "live_api" if live else "offline_deterministic",
        "num_questions": n,
        "top_k": top_k,
        "recall_at_k": round(hits / n, 3),
        "precision_at_k": round(precision_sum / n, 3),
        "mrr": round(rr_sum / n, 3),
        "ndcg_at_k": round(ndcg_sum / n, 3),
        "context_precision": round(ctx_precision_sum / n, 3),
        "context_recall": round(ctx_recall_sum / n, 3),
        "per_question": per_question,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG retrieval and groundedness.")
    parser.add_argument("--live", action="store_true", help="Use live .env LLM + embeddings API.")
    parser.add_argument("--top-k", type=int, default=2, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    report = evaluate_rag(EVAL_SET, top_k=args.top_k, live=args.live)
    print(f"Mode: {report['mode']} | Questions: {report['num_questions']} | Top-K: {report['top_k']}")
    print(
        f"Recall@{report['top_k']}: {report['recall_at_k']} | "
        f"Precision@{report['top_k']}: {report['precision_at_k']} | "
        f"MRR: {report['mrr']} | "
        f"NDCG@{report['top_k']}: {report['ndcg_at_k']} | "
        f"Context Precision: {report['context_precision']} | "
        f"Context Recall: {report['context_recall']}\n"
    )
    for row in report["per_question"]:
        print(f"- {row['question']}")
        print(
            f"  Hit: {row['hit_at_k']} | P@K={row['precision_at_k']} | RR={row['reciprocal_rank']} | "
            f"NDCG@K={row['ndcg_at_k']} | CtxP={row['context_precision']} | CtxR={row['context_recall']} | "
            f"Docs: {row['retrieved_docs']} | KW Recall: {row['keyword_recall']}"
        )
        if "faithfulness_judge" in row:
            print(f"  Judge: {row['faithfulness_judge']}")
