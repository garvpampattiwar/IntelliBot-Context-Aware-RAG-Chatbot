# IntelliBot — RAGAS Evaluation Report

**Generated:** 2026-12-25 15:34:05 UTC  
**Evaluation Mode:** Deterministic Offline Metrics (no OPENAI_API_KEY configured for LLM-as-a-Judge)  
**LLM Backend:** Grounded Extractive Engine  
**Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`  
**Vector Store:** ChromaDB (persistent, cosine)  
**Benchmark Size:** 22 cases (16 grounded QA + 6 out-of-scope)

## Summary Metrics

| Metric | Score | Target | Status |
| :--- | ---: | ---: | :--- |
| **Faithfulness** | 1.0000 | >= 0.80 | PASS |
| **Answer Relevancy** | 0.8547 | >= 0.70 | PASS |
| **Context Precision** | 0.8889 | >= 0.75 | PASS |
| **Context Recall** | 0.9708 | >= 0.75 | PASS |
| **Hallucination Refusal Rate** | 100.0% | 100% | PASS |
| **Avg Retrieval Latency** | 20.71 ms | < 2000 ms | PASS |
| **Max Retrieval Latency** | 210.76 ms | < 2000 ms | PASS |
| **Sub-2s Latency Compliance** | 100.0% | 100% | PASS |
| **Overall Benchmark Pass Rate** | 95.5% (21/22) | >= 90% | PASS |

## Detailed Test Results (22 Cases)

| # | Category | Question | Top Cosine | Faithfulness | Relevancy | Context Prec. | Context Recall | Latency | Status |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `grounded_qa` | How many days of paid annual leave do full-time employees receive each year? | 0.564 | 1.00 | 0.92 | 1.00 | 1.00 | 26.3 ms | **PASS** |
| 2 | `grounded_qa` | How many unused annual leave days can be carried forward to the next year? | 0.569 | 1.00 | 0.90 | 1.00 | 1.00 | 14.6 ms | **PASS** |
| 3 | `grounded_qa` | How many days of paid sick leave are employees granted annually? | 0.745 | 1.00 | 0.91 | 1.00 | 1.00 | 210.8 ms | **PASS** |
| 4 | `grounded_qa` | How many weeks of paid parental leave are offered to primary and secondary caregivers? | 0.717 | 1.00 | 0.90 | 1.00 | 1.00 | 7.2 ms | **PASS** |
| 5 | `grounded_qa` | What is the annual learning and development budget for courses and certifications? | 0.509 | 1.00 | 0.88 | 1.00 | 1.00 | 8.2 ms | **PASS** |
| 6 | `grounded_qa` | What are the core working hours for Code A Nova employees? | 0.671 | 1.00 | 0.89 | 0.64 | 1.00 | 9.7 ms | **PASS** |
| 7 | `grounded_qa` | How long is the onboarding and probation period for new hires? | 0.659 | 1.00 | 0.77 | 1.00 | 1.00 | 15.6 ms | **PASS** |
| 8 | `grounded_qa` | What is the HR contact email and response SLA? | 0.441 | 1.00 | 0.80 | 0.42 | 0.90 | 12.9 ms | **FAIL** |
| 9 | `grounded_qa` | How often must employees rotate their VPN and corporate passwords? | 0.413 | 1.00 | 0.83 | 0.58 | 1.00 | 10.2 ms | **PASS** |
| 10 | `grounded_qa` | How quickly must a suspected data breach or phishing incident be reported? | 0.595 | 1.00 | 0.89 | 1.00 | 1.00 | 11.0 ms | **PASS** |
| 11 | `grounded_qa` | What encryption standards are required for confidential data and laptops? | 0.550 | 1.00 | 0.70 | 1.00 | 0.83 | 7.8 ms | **PASS** |
| 12 | `grounded_qa` | What is the home office setup stipend and monthly internet reimbursement for remote workers? | 0.718 | 1.00 | 0.95 | 1.00 | 1.00 | 11.7 ms | **PASS** |
| 13 | `grounded_qa` | When is the weekly No-Meeting Focus Block scheduled? | 0.418 | 1.00 | 0.85 | 0.58 | 1.00 | 8.1 ms | **PASS** |
| 14 | `grounded_qa` | How many days per year can employees work remotely from another city or approved country? | 0.554 | 1.00 | 0.96 | 1.00 | 1.00 | 12.4 ms | **PASS** |
| 15 | `grounded_qa` | What SLA uptime does Code A Nova IntelliCloud Enterprise guarantee? | 0.730 | 1.00 | 0.61 | 1.00 | 0.80 | 15.1 ms | **PASS** |
| 16 | `grounded_qa` | What are the monthly prices for the IntelliCloud Starter and Team plans? | 0.602 | 1.00 | 0.93 | 1.00 | 1.00 | 11.8 ms | **PASS** |
| 17 | `hallucination_guard` | Who won the FIFA World Cup in 2022 and what was the final score? | 0.070 | 1.00 | 1.00 | 1.00 | 1.00 | 10.5 ms | **PASS** |
| 18 | `hallucination_guard` | What is the current stock price of Apple and NVIDIA today? | 0.269 | 1.00 | 1.00 | 1.00 | 1.00 | 8.2 ms | **PASS** |
| 19 | `hallucination_guard` | Give me a recipe for chocolate chip cookies with baking temperature. | 0.093 | 1.00 | 1.00 | 1.00 | 1.00 | 17.8 ms | **PASS** |
| 20 | `hallucination_guard` | Who is the current Prime Minister of the United Kingdom? | 0.038 | 1.00 | 1.00 | 1.00 | 1.00 | 7.7 ms | **PASS** |
| 21 | `hallucination_guard` | What is the distance from Earth to Mars in kilometers? | 0.178 | 1.00 | 1.00 | 1.00 | 1.00 | 7.2 ms | **PASS** |
| 22 | `hallucination_guard` | Summarize the plot of the movie Inception directed by Christopher Nolan. | 0.181 | 1.00 | 1.00 | 1.00 | 1.00 | 10.7 ms | **PASS** |

## Methodology Notes

- **Official RAGAS Mode:** Automatically runs `ragas.evaluate()` with `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall` when `OPENAI_API_KEY` is set in `.env`.
- **Deterministic Offline Mode:** Computes reproducible lexical/rank-based approximations when no LLM judge key is configured so all metrics are real measured outputs, never hardcoded placeholders.
