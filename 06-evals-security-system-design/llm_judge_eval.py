import re
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    question: str
    context: str
    answer: str


@dataclass(frozen=True)
class JudgeScore:
    faithfulness: int  # 1-5: grounded strictly in context
    relevance: int     # 1-5: directly answers the question
    reason: str


@dataclass(frozen=True)
class EvalResult:
    sample_id: str
    passed: bool
    faithfulness: int
    relevance: int
    has_citation: bool
    reason: str


class JudgeClient(Protocol):
    """Protocol so a live LLM-as-a-Judge client can replace the local heuristic judge."""

    def score(self, sample: EvalSample) -> JudgeScore: ...


class HeuristicJudge:
    """Deterministic offline judge mimicking rubric-based RAG evaluation."""

    _STOPWORDS = {
        "the", "is", "a", "an", "of", "to", "in", "for", "and", "or",
        "what", "how", "when", "does", "do", "are", "with", "on", "your",
    }

    def _keywords(self, text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return {t for t in tokens if len(t) > 2 and t not in self._STOPWORDS}

    def score(self, sample: EvalSample) -> JudgeScore:
        ans_kw = self._keywords(sample.answer)
        ctx_kw = self._keywords(sample.context)
        q_kw = self._keywords(sample.question)

        if not ans_kw:
            return JudgeScore(faithfulness=1, relevance=1, reason="empty answer")

        grounding_ratio = len(ans_kw & ctx_kw) / len(ans_kw)
        relevance_ratio = len(ans_kw & q_kw) / max(1, len(q_kw))

        if grounding_ratio >= 0.65:
            faithfulness = 5
        elif grounding_ratio >= 0.45:
            faithfulness = 4
        elif grounding_ratio >= 0.25:
            faithfulness = 2
        else:
            faithfulness = 1

        if relevance_ratio >= 0.6:
            relevance = 5
        elif relevance_ratio >= 0.4:
            relevance = 4
        elif relevance_ratio >= 0.2:
            relevance = 2
        else:
            relevance = 1

        notes: list[str] = []
        if faithfulness < 4:
            notes.append("ungrounded claims")
        if relevance < 4:
            notes.append("weak question coverage")
        return JudgeScore(
            faithfulness=faithfulness,
            relevance=relevance,
            reason=", ".join(notes) if notes else "grounded and relevant",
        )


def has_citation(answer: str) -> bool:
    """Deterministic check: verify answer includes at least one bracketed source tag like [doc1]."""
    return bool(re.search(r"\[[a-zA-Z0-9_-]+\]", answer))


def evaluate_dataset(
    samples: list[EvalSample],
    judge: JudgeClient,
    min_score: int = 4,
    require_citation: bool = True,
) -> dict:
    """Run deterministic + judge evaluations over a golden dataset."""
    results: list[EvalResult] = []

    for sample in samples:
        cited = has_citation(sample.answer)
        j = judge.score(sample)
        passed = (
            j.faithfulness >= min_score
            and j.relevance >= min_score
            and (cited if require_citation else True)
        )
        results.append(
            EvalResult(
                sample_id=sample.sample_id,
                passed=passed,
                faithfulness=j.faithfulness,
                relevance=j.relevance,
                has_citation=cited,
                reason=j.reason,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    avg_faith = round(sum(r.faithfulness for r in results) / total, 2) if total else 0.0
    avg_rel = round(sum(r.relevance for r in results) / total, 2) if total else 0.0

    return {
        "results": results,
        "total": total,
        "passed": passed_count,
        "pass_rate": round((passed_count / total) * 100, 1) if total else 0.0,
        "avg_faithfulness": avg_faith,
        "avg_relevance": avg_rel,
    }


if __name__ == "__main__":
    golden_samples = [
        EvalSample(
            sample_id="eval_01",
            question="How many days do customers have to request a refund?",
            context="[doc1] Customers can request a full refund within 30 days of purchase.",
            answer="Customers can request a full refund within 30 days of purchase [doc1].",
        ),
        EvalSample(
            sample_id="eval_02",
            question="How many days do customers have to request a refund?",
            context="[doc1] Customers can request a full refund within 30 days of purchase.",
            answer="Refunds include free overnight shipping and a lifetime warranty extension.",
        ),
        EvalSample(
            sample_id="eval_03",
            question="How many days do customers have to request a refund?",
            context="[doc1] Support hours are Monday through Friday, 9am to 5pm EST.",
            answer="Support hours are Monday through Friday, 9am to 5pm EST [doc1].",
        ),
    ]

    report = evaluate_dataset(golden_samples, judge=HeuristicJudge())
    for r in report["results"]:
        status = "PASS" if r.passed else "FAIL"
        print(
            f"[{r.sample_id}] {status} | faith={r.faithfulness}/5 rel={r.relevance}/5 "
            f"citation={r.has_citation} ({r.reason})"
        )

    print(
        f"\nSummary: {report['passed']}/{report['total']} passed ({report['pass_rate']}%) | "
        f"Avg Faithfulness: {report['avg_faithfulness']} | Avg Relevance: {report['avg_relevance']}"
    )
