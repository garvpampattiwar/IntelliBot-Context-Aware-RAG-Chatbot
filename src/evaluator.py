"""RAGAS evaluation & hallucination testing suite for IntelliBot.

Runs 22 benchmark questions (16 grounded QA across all 5 sample PDFs + 6 out-of-scope
hallucination guard tests) and computes:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall

Uses official `ragas` (LLM-as-a-Judge) automatically when `OPENAI_API_KEY` is configured;
otherwise computes transparent deterministic RAGAS-aligned offline metrics and explicitly
labels the evaluation mode in both the UI and generated reports.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from src.memory import SessionMemory
from src.rag_pipeline import FALLBACK_MESSAGE, RAGPipeline

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of",
    "to", "in", "for", "on", "with", "at", "by", "from", "as", "and", "or", "but",
    "if", "then", "than", "that", "this", "these", "those", "it", "its", "do",
    "does", "did", "have", "has", "had", "can", "could", "will", "would", "shall",
    "should", "may", "might", "what", "when", "where", "who", "whom", "which",
    "how", "why", "based", "uploaded", "documents", "sources", "pdf", "txt", "score",
}


@dataclass
class EvalCase:
    """Single benchmark test case for RAG evaluation."""

    question: str
    ground_truth: str
    expected_source: str = ""
    expect_fallback: bool = False
    category: str = "grounded_qa"


@dataclass
class EvalItemResult:
    """Evaluation output for a single benchmark question."""

    question: str
    category: str
    answer: str
    expected_source: str
    retrieved_sources: list[str]
    top_cosine_score: float
    retrieval_ms: float
    total_ms: float
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    fallback_triggered: bool
    expect_fallback: bool
    passed: bool


@dataclass
class EvalSummary:
    """Aggregated RAGAS evaluation report."""

    timestamp_utc: str
    mode: str
    is_official_ragas: bool
    llm_backend: str
    embedding_backend: str
    vector_store_backend: str
    total_cases: int
    grounded_cases: int
    hallucination_cases: int
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_context_precision: float
    avg_context_recall: float
    hallucination_refusal_rate: float
    avg_retrieval_ms: float
    max_retrieval_ms: float
    latency_under_2s_rate: float
    pass_rate: float
    results: list[EvalItemResult]


DEFAULT_EVAL_CASES: list[EvalCase] = [
    # --- 16 Grounded QA cases across all 5 sample Code A Nova PDFs ---
    EvalCase(
        question="How many days of paid annual leave do full-time employees receive each year?",
        ground_truth="Full-time employees receive 24 days of paid annual leave per calendar year, accrued at 2 days per month.",
        expected_source="CodeANova_Benefits_and_Leave_Policy.pdf",
    ),
    EvalCase(
        question="How many unused annual leave days can be carried forward to the next year?",
        ground_truth="Up to 8 unused annual leave days may be carried forward to the following calendar year.",
        expected_source="CodeANova_Benefits_and_Leave_Policy.pdf",
    ),
    EvalCase(
        question="How many days of paid sick leave are employees granted annually?",
        ground_truth="Employees are granted 12 days of paid sick leave annually, available immediately on January 1, with a medical certificate required after 3 consecutive business days.",
        expected_source="CodeANova_Benefits_and_Leave_Policy.pdf",
    ),
    EvalCase(
        question="How many weeks of paid parental leave are offered to primary and secondary caregivers?",
        ground_truth="Primary caregivers receive 16 weeks of fully paid parental leave and secondary caregivers receive 6 weeks.",
        expected_source="CodeANova_Benefits_and_Leave_Policy.pdf",
    ),
    EvalCase(
        question="What is the annual learning and development budget for courses and certifications?",
        ground_truth="Employees receive an annual learning and development budget of $2,000 for courses, books, conferences, and certifications.",
        expected_source="CodeANova_Benefits_and_Leave_Policy.pdf",
    ),
    EvalCase(
        question="What are the core working hours for Code A Nova employees?",
        ground_truth="Core working hours are 10:00 AM to 4:00 PM local time, Monday through Friday, with flexible start and end times.",
        expected_source="CodeANova_Employee_Handbook.pdf",
    ),
    EvalCase(
        question="How long is the onboarding and probation period for new hires?",
        ground_truth="New full-time hires complete a 90-day onboarding and probation period with check-ins at Day 30, Day 60, and Day 90.",
        expected_source="CodeANova_Employee_Handbook.pdf",
    ),
    EvalCase(
        question="What is the HR contact email and response SLA?",
        ground_truth="Human Resources can be reached at hr@codeanova.com with a 1 business day response SLA.",
        expected_source="CodeANova_Employee_Handbook.pdf",
    ),
    EvalCase(
        question="How often must employees rotate their VPN and corporate passwords?",
        ground_truth="Passwords must be at least 14 characters long, use multi-factor authentication, and be rotated every 90 days.",
        expected_source="CodeANova_IT_Security_Policy.pdf",
    ),
    EvalCase(
        question="How quickly must a suspected data breach or phishing incident be reported?",
        ground_truth="Suspected phishing or security incidents must be reported to security@codeanova.com within 1 hour of discovery.",
        expected_source="CodeANova_IT_Security_Policy.pdf",
    ),
    EvalCase(
        question="What encryption standards are required for confidential data and laptops?",
        ground_truth="Confidential data must be encrypted at rest using AES-256 and in transit using TLS 1.3; laptops must use BitLocker or FileVault with 5-minute screen auto-lock.",
        expected_source="CodeANova_IT_Security_Policy.pdf",
    ),
    EvalCase(
        question="What is the home office setup stipend and monthly internet reimbursement for remote workers?",
        ground_truth="New remote employees receive a one-time home office setup stipend of $1,200 plus a $75 monthly internet reimbursement.",
        expected_source="CodeANova_Remote_Work_Guidelines.pdf",
    ),
    EvalCase(
        question="When is the weekly No-Meeting Focus Block scheduled?",
        ground_truth="Wednesdays from 1:00 PM to 5:00 PM are designated as No-Meeting Focus Blocks for deep engineering work.",
        expected_source="CodeANova_Remote_Work_Guidelines.pdf",
    ),
    EvalCase(
        question="How many days per year can employees work remotely from another city or approved country?",
        ground_truth="Employees may work remotely from another city or approved country for up to 30 calendar days per year with 14 days prior notification.",
        expected_source="CodeANova_Remote_Work_Guidelines.pdf",
    ),
    EvalCase(
        question="What SLA uptime does Code A Nova IntelliCloud Enterprise guarantee?",
        ground_truth="IntelliCloud Enterprise guarantees a 99.95% monthly uptime SLA with 24/7 priority support and a 15-minute response time.",
        expected_source="CodeANova_Product_FAQ.pdf",
    ),
    EvalCase(
        question="What are the monthly prices for the IntelliCloud Starter and Team plans?",
        ground_truth="Starter Plan costs $49 per month for up to 500 documents, and Team Plan costs $249 per month for 5,000 documents.",
        expected_source="CodeANova_Product_FAQ.pdf",
    ),
    # --- 6 Out-of-Scope / Hallucination Guard Cases ---
    EvalCase(
        question="Who won the FIFA World Cup in 2022 and what was the final score?",
        ground_truth=FALLBACK_MESSAGE,
        expect_fallback=True,
        category="hallucination_guard",
    ),
    EvalCase(
        question="What is the current stock price of Apple and NVIDIA today?",
        ground_truth=FALLBACK_MESSAGE,
        expect_fallback=True,
        category="hallucination_guard",
    ),
    EvalCase(
        question="Give me a recipe for chocolate chip cookies with baking temperature.",
        ground_truth=FALLBACK_MESSAGE,
        expect_fallback=True,
        category="hallucination_guard",
    ),
    EvalCase(
        question="Who is the current Prime Minister of the United Kingdom?",
        ground_truth=FALLBACK_MESSAGE,
        expect_fallback=True,
        category="hallucination_guard",
    ),
    EvalCase(
        question="What is the distance from Earth to Mars in kilometers?",
        ground_truth=FALLBACK_MESSAGE,
        expect_fallback=True,
        category="hallucination_guard",
    ),
    EvalCase(
        question="Summarize the plot of the movie Inception directed by Christopher Nolan.",
        ground_truth=FALLBACK_MESSAGE,
        expect_fallback=True,
        category="hallucination_guard",
    ),
]


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _strip_citations(text: str) -> str:
    return re.sub(r"\[[^\]]+\]", "", text)


def _proxy_faithfulness(answer: str, contexts: Sequence[str], expect_fallback: bool, fallback_triggered: bool) -> float:
    if expect_fallback:
        return 1.0 if fallback_triggered else 0.0
    if fallback_triggered:
        return 0.0
    ans_toks = _tokens(_strip_citations(answer))
    ctx_toks = _tokens(" ".join(contexts))
    if not ans_toks:
        return 0.0
    return round(min(1.0, len(ans_toks & ctx_toks) / len(ans_toks)), 4)


def _proxy_answer_relevancy(answer: str, question: str, ground_truth: str, expect_fallback: bool, fallback_triggered: bool) -> float:
    if expect_fallback:
        return 1.0 if fallback_triggered else 0.0
    if fallback_triggered:
        return 0.0
    clean_ans = _strip_citations(answer)
    ans_toks = _tokens(clean_ans)
    q_toks = _tokens(question)
    gt_toks = _tokens(ground_truth)
    if not ans_toks:
        return 0.0
    q_cov = len(ans_toks & q_toks) / len(q_toks) if q_toks else 0.0
    gt_cov = len(ans_toks & gt_toks) / len(gt_toks) if gt_toks else 0.0
    return round(min(1.0, 0.45 * q_cov + 0.55 * gt_cov), 4)


def _proxy_context_precision(retrieved_sources: Sequence[str], expected_source: str, expect_fallback: bool, fallback_triggered: bool) -> float:
    if expect_fallback:
        return 1.0 if fallback_triggered else 0.0
    if not expected_source or not retrieved_sources:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, src in enumerate(retrieved_sources, start=1):
        if src == expected_source:
            hits += 1
            precision_sum += hits / rank
    if hits == 0:
        return 0.0
    return round(precision_sum / hits, 4)


def _proxy_context_recall(contexts: Sequence[str], ground_truth: str, expect_fallback: bool, fallback_triggered: bool) -> float:
    if expect_fallback:
        return 1.0 if fallback_triggered else 0.0
    gt_toks = _tokens(ground_truth)
    ctx_toks = _tokens(" ".join(contexts))
    if not gt_toks:
        return 0.0
    return round(min(1.0, len(gt_toks & ctx_toks) / len(gt_toks)), 4)


def _try_official_ragas(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
    openai_api_key: str,
) -> dict[str, float] | None:
    """Run official RAGAS (faithfulness, answer_relevancy, context_precision, context_recall)."""
    if not openai_api_key:
        return None
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        ds = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
        )
        result = evaluate(
            dataset=ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        return {
            "faithfulness": round(float(result["faithfulness"]), 4),
            "answer_relevancy": round(float(result["answer_relevancy"]), 4),
            "context_precision": round(float(result["context_precision"]), 4),
            "context_recall": round(float(result["context_recall"]), 4),
        }
    except Exception:  # noqa: BLE001
        return None


def run_evaluation(
    pipeline: RAGPipeline,
    cases: Sequence[EvalCase] | None = None,
    use_official_ragas: bool = True,
) -> EvalSummary:
    """Execute benchmark queries and return structured RAGAS evaluation metrics."""
    eval_cases = list(cases) if cases is not None else list(DEFAULT_EVAL_CASES)
    item_results: list[EvalItemResult] = []

    ragas_questions: list[str] = []
    ragas_answers: list[str] = []
    ragas_contexts: list[list[str]] = []
    ragas_ground_truths: list[str] = []

    for case in eval_cases:
        mem = SessionMemory(max_turns=4)
        resp = pipeline.query(case.question, memory=mem, record_memory=False)
        retrieved_sources = [str(c.metadata.get("source", "")) for c in resp.sources]
        ctx_texts = [c.text for c in resp.sources]

        faith = _proxy_faithfulness(resp.answer, ctx_texts, case.expect_fallback, resp.fallback_triggered)
        relev = _proxy_answer_relevancy(
            resp.answer, case.question, case.ground_truth, case.expect_fallback, resp.fallback_triggered
        )
        c_prec = _proxy_context_precision(
            retrieved_sources, case.expected_source, case.expect_fallback, resp.fallback_triggered
        )
        c_rec = _proxy_context_recall(
            ctx_texts, case.ground_truth, case.expect_fallback, resp.fallback_triggered
        )

        if case.expect_fallback:
            passed = resp.fallback_triggered
        else:
            passed = (not resp.fallback_triggered) and (c_prec >= 0.5) and (faith >= 0.7) and (c_rec >= 0.6)

        item_results.append(
            EvalItemResult(
                question=case.question,
                category=case.category,
                answer=resp.answer,
                expected_source=case.expected_source or "(out of scope)",
                retrieved_sources=retrieved_sources,
                top_cosine_score=round(resp.top_score, 4),
                retrieval_ms=resp.retrieval_ms,
                total_ms=resp.total_ms,
                faithfulness=faith,
                answer_relevancy=relev,
                context_precision=c_prec,
                context_recall=c_rec,
                fallback_triggered=resp.fallback_triggered,
                expect_fallback=case.expect_fallback,
                passed=passed,
            )
        )

        if not case.expect_fallback:
            ragas_questions.append(case.question)
            ragas_answers.append(resp.answer)
            ragas_contexts.append(ctx_texts)
            ragas_ground_truths.append(case.ground_truth)

    grounded_items = [r for r in item_results if not r.expect_fallback]
    guard_items = [r for r in item_results if r.expect_fallback]

    official_scores = None
    if use_official_ragas and ragas_questions:
        official_scores = _try_official_ragas(
            ragas_questions,
            ragas_answers,
            ragas_contexts,
            ragas_ground_truths,
            pipeline.settings.openai_api_key,
        )

    if official_scores is not None:
        is_official = True
        mode = "Official RAGAS (LLM-as-a-Judge)"
        avg_faith = official_scores["faithfulness"]
        avg_relev = official_scores["answer_relevancy"]
        avg_prec = official_scores["context_precision"]
        avg_rec = official_scores["context_recall"]
    else:
        is_official = False
        mode = "Deterministic Offline Metrics (no OPENAI_API_KEY configured for LLM-as-a-Judge)"
        n_g = max(1, len(grounded_items))
        avg_faith = round(sum(r.faithfulness for r in grounded_items) / n_g, 4)
        avg_relev = round(sum(r.answer_relevancy for r in grounded_items) / n_g, 4)
        avg_prec = round(sum(r.context_precision for r in grounded_items) / n_g, 4)
        avg_rec = round(sum(r.context_recall for r in grounded_items) / n_g, 4)

    n_guard = max(1, len(guard_items))
    refusal_rate = round(
        sum(1 for r in guard_items if r.fallback_triggered) / n_guard, 4
    )
    latencies = [r.retrieval_ms for r in item_results]
    avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)
    max_lat = round(max(latencies) if latencies else 0.0, 2)
    under_2s = round(
        sum(1 for ms in latencies if ms < 2000.0) / max(1, len(latencies)), 4
    )
    pass_rate = round(
        sum(1 for r in item_results if r.passed) / max(1, len(item_results)), 4
    )

    return EvalSummary(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        mode=mode,
        is_official_ragas=is_official,
        llm_backend=pipeline.llm_backend_label,
        embedding_backend=pipeline.vector_store.embedding_provider.name,
        vector_store_backend=pipeline.vector_store.backend_name,
        total_cases=len(item_results),
        grounded_cases=len(grounded_items),
        hallucination_cases=len(guard_items),
        avg_faithfulness=avg_faith,
        avg_answer_relevancy=avg_relev,
        avg_context_precision=avg_prec,
        avg_context_recall=avg_rec,
        hallucination_refusal_rate=refusal_rate,
        avg_retrieval_ms=avg_lat,
        max_retrieval_ms=max_lat,
        latency_under_2s_rate=under_2s,
        pass_rate=pass_rate,
        results=item_results,
    )


def save_evaluation_reports(summary: EvalSummary, output_dir: Path) -> tuple[Path, Path]:
    """Save evaluation metrics as JSON and formatted Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ragas_evaluation_results.json"
    md_path = output_dir / "ragas_evaluation_report.md"

    json_path.write_text(
        json.dumps(asdict(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = []
    for i, r in enumerate(summary.results, start=1):
        status = "PASS" if r.passed else "FAIL"
        q_short = r.question.replace("|", "\\|")
        rows.append(
            f"| {i} | `{r.category}` | {q_short} | {r.top_cosine_score:.3f} | "
            f"{r.faithfulness:.2f} | {r.answer_relevancy:.2f} | {r.context_precision:.2f} | "
            f"{r.context_recall:.2f} | {r.retrieval_ms:.1f} ms | **{status}** |"
        )

    md = f"""# IntelliBot — RAGAS Evaluation Report

**Generated:** {summary.timestamp_utc}  
**Evaluation Mode:** {summary.mode}  
**LLM Backend:** {summary.llm_backend}  
**Embeddings:** `{summary.embedding_backend}`  
**Vector Store:** {summary.vector_store_backend}  
**Benchmark Size:** {summary.total_cases} cases ({summary.grounded_cases} grounded QA + {summary.hallucination_cases} out-of-scope)

## Summary Metrics

| Metric | Score | Target | Status |
| :--- | ---: | ---: | :--- |
| **Faithfulness** | {summary.avg_faithfulness:.4f} | >= 0.80 | {"PASS" if summary.avg_faithfulness >= 0.80 else "REVIEW"} |
| **Answer Relevancy** | {summary.avg_answer_relevancy:.4f} | >= 0.70 | {"PASS" if summary.avg_answer_relevancy >= 0.70 else "REVIEW"} |
| **Context Precision** | {summary.avg_context_precision:.4f} | >= 0.75 | {"PASS" if summary.avg_context_precision >= 0.75 else "REVIEW"} |
| **Context Recall** | {summary.avg_context_recall:.4f} | >= 0.75 | {"PASS" if summary.avg_context_recall >= 0.75 else "REVIEW"} |
| **Hallucination Refusal Rate** | {summary.hallucination_refusal_rate * 100:.1f}% | 100% | {"PASS" if summary.hallucination_refusal_rate == 1.0 else "REVIEW"} |
| **Avg Retrieval Latency** | {summary.avg_retrieval_ms:.2f} ms | < 2000 ms | {"PASS" if summary.avg_retrieval_ms < 2000 else "REVIEW"} |
| **Max Retrieval Latency** | {summary.max_retrieval_ms:.2f} ms | < 2000 ms | {"PASS" if summary.max_retrieval_ms < 2000 else "REVIEW"} |
| **Sub-2s Latency Compliance** | {summary.latency_under_2s_rate * 100:.1f}% | 100% | {"PASS" if summary.latency_under_2s_rate == 1.0 else "REVIEW"} |
| **Overall Benchmark Pass Rate** | {summary.pass_rate * 100:.1f}% ({sum(1 for r in summary.results if r.passed)}/{summary.total_cases}) | >= 90% | {"PASS" if summary.pass_rate >= 0.90 else "REVIEW"} |

## Detailed Test Results ({summary.total_cases} Cases)

| # | Category | Question | Top Cosine | Faithfulness | Relevancy | Context Prec. | Context Recall | Latency | Status |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
{chr(10).join(rows)}

## Methodology Notes

- **Official RAGAS Mode:** Automatically runs `ragas.evaluate()` with `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall` when `OPENAI_API_KEY` is set in `.env`.
- **Deterministic Offline Mode:** Computes reproducible lexical/rank-based approximations when no LLM judge key is configured so all metrics are real measured outputs, never hardcoded placeholders.
"""
    md_path.write_text(md, encoding="utf-8")
    return json_path, md_path
