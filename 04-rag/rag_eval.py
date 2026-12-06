import argparse
import json
import sys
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


def evaluate_rag(eval_set: list[dict], top_k: int = 2, live: bool = False) -> dict:
    """Evaluate retrieval (Recall@K, MRR) and generation quality over a golden dataset."""
    retriever = HybridRetriever(SAMPLE_DOCS, use_api_embeddings=live)

    hits = 0
    rr_sum = 0.0
    per_question: list[dict] = []

    for item in eval_set:
        q = item["question"]
        expected_doc = item["expected_doc_id"]
        res = answer_query(q, retriever, top_k=top_k, use_llm=live)

        retrieved_docs = [c["doc_id"] for c in res["retrieved_chunks"]]
        hit = expected_doc in retrieved_docs
        rank = retrieved_docs.index(expected_doc) + 1 if hit else 0
        rr = (1.0 / rank) if rank else 0.0

        hits += int(hit)
        rr_sum += rr

        answer_lower = res["answer"].lower()
        kw_hits = sum(1 for kw in item["expected_keywords"] if kw.lower() in answer_lower)
        kw_recall = round(kw_hits / len(item["expected_keywords"]), 2)

        row = {
            "question": q,
            "expected_doc_id": expected_doc,
            "retrieved_docs": retrieved_docs,
            "hit_at_k": hit,
            "reciprocal_rank": round(rr, 3),
            "keyword_recall": kw_recall,
            "citations": res["citations"],
        }

        if live:
            ctx = "\n".join(f"[{c['chunk_id']}] {c['text']}" for c in res["retrieved_chunks"])
            row["faithfulness_judge"] = judge_faithfulness(q, ctx, res["answer"])

        per_question.append(row)

    n = len(eval_set)
    return {
        "mode": "live_api" if live else "offline_deterministic",
        "num_questions": n,
        "top_k": top_k,
        "recall_at_k": round(hits / n, 3),
        "mrr": round(rr_sum / n, 3),
        "per_question": per_question,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG retrieval and groundedness.")
    parser.add_argument("--live", action="store_true", help="Use live .env LLM + embeddings API.")
    parser.add_argument("--top-k", type=int, default=2, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    report = evaluate_rag(EVAL_SET, top_k=args.top_k, live=args.live)
    print(f"Mode: {report['mode']} | Questions: {report['num_questions']} | Top-K: {report['top_k']}")
    print(f"Recall@{report['top_k']}: {report['recall_at_k']} | MRR: {report['mrr']}\n")
    for row in report["per_question"]:
        print(f"- {row['question']}")
        print(f"  Hit: {row['hit_at_k']} (RR={row['reciprocal_rank']}) | Docs: {row['retrieved_docs']} | KW Recall: {row['keyword_recall']}")
        if "faithfulness_judge" in row:
            print(f"  Judge: {row['faithfulness_judge']}")
