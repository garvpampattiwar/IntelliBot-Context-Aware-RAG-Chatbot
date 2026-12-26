# IntelliBot — Context-Aware RAG Chatbot

**Code A Nova • Internship Program 2026 (Artificial Intelligence)**

IntelliBot is a production-structured **Retrieval-Augmented Generation (RAG)** chatbot that answers questions **exclusively from your uploaded PDF and TXT knowledge base** — with inline source citations, cosine similarity scoring, multi-turn conversation memory, hallucination guardrails, and a RAGAS evaluation suite.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Ingestion["1. Ingestion Pipeline"]
        A["PDF / TXT Upload"] --> B["PyMuPDF (fitz) Loader<br/>(graceful error handling)"]
        B --> C["RecursiveCharacterTextSplitter<br/>(chunk=700, overlap=120)"]
        C --> D["Embedding Model<br/>(SentenceTransformers / OpenAI / Local)"]
        D --> E[("ChromaDB Persistent<br/>Vector Store (Cosine)")]
    end

    subgraph Runtime["2. Retrieval, Memory & Generation"]
        Q["User Query"] --> M["ConversationBufferMemory<br/>(follow-up rewriting)"]
        M --> R["Top-K Cosine Search<br/>(< 2s latency)"]
        E --> R
        R --> G{"Similarity<br/>Threshold Gate"}
        G -- "Below threshold" --> F["Hallucination Guard<br/>Fallback Response"]
        G -- "Relevant chunks" --> P["Grounded System Prompt<br/>+ Context + Chat History"]
        P --> L["LLM Backend<br/>(OpenAI / HuggingFace / Extractive)"]
        L --> V{"Post-Generation<br/>Grounding Check"}
        V -- "Pass" --> O["Cited Answer + Sources<br/>(Streamlit UI)"]
        V -- "Fail" --> F
    end

    subgraph Eval["3. Evaluation"]
        O -.-> EV["RAGAS Suite<br/>Faithfulness • Relevancy • Precision"]
    end
```

---

## Key Features

- **Resilient PDF & TXT Ingestion (max 25 MB):** Parses PDFs page-by-page using PyMuPDF (`pymupdf`) and rejects empty, corrupt, encrypted, scanned-only, unsupported, oversized (>25 MB), and duplicate (`doc_hash`) files with clear error messages.
- **Recursive Chunking Pipeline:** Uses LangChain `RecursiveCharacterTextSplitter` with configurable chunk size and overlap and stable deterministic chunk IDs for idempotent upserts.
- **Persistent Cosine Vector Store:** ChromaDB persistent storage (`hnsw:space: cosine`) with top-K similarity scoring, per-document deletion, and sub-2s retrieval latency (with automatic persistent JSON cosine fallback if ChromaDB is unavailable).
- **Multi-Turn Conversation Memory:** Wraps LangChain `ConversationBufferMemory` with session management, bounded turn history, and follow-up query rewriting.
- **Grounded Answers with Citations:** Strict system prompting, cosine similarity threshold gate, and post-generation token-grounding verification with safe fallback refusal (no external world-knowledge leakage).
- **Flexible Provider Architecture:** Supports **OpenAI** (`gpt-4o-mini` / `text-embedding-3-small`), **HuggingFace Inference** (`Mistral-7B-Instruct`), and **SentenceTransformers** (`all-MiniLM-L6-v2`) via `.env` — plus an offline **Grounded Extractive Engine** so the app runs out-of-the-box with zero API keys.
- **Enterprise SaaS Streamlit UI:** External stylesheet (`assets/styles.css`), Inter font, navy sidebar (`#0F172A`), single blue accent (`#2563EB`), Lucide SVG line icons, compact header with measured response time, streaming answers, clickable citation chips, chat export (MD/JSON), and responsive breakpoints (1920px / 1366px / mobile).
- **RAGAS Evaluation & Reports:** Runs **22 benchmark questions** (16 grounded QA + 6 out-of-scope refusal tests) covering **faithfulness, answer relevancy, context precision, and context recall**, exporting Markdown and JSON reports (automatically uses Official RAGAS LLM-as-a-Judge when `OPENAI_API_KEY` is configured).

---

## Project Structure

```text
IntelliBot — Context-Aware RAG Chatbot/
├── app.py                              # Streamlit chat UI & evaluation dashboard
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template (no secrets)
├── .streamlit/config.toml              # Streamlit theme & upload settings
├── src/
│   ├── config.py                       # python-dotenv centralized config
│   ├── document_loader.py              # PyMuPDF (fitz) PDF & TXT loader
│   ├── chunker.py                      # RecursiveCharacterTextSplitter pipeline
│   ├── embeddings.py                   # SentenceTransformers / OpenAI / Local embeddings
│   ├── vector_store.py                 # Persistent ChromaDB cosine store
│   ├── memory.py                       # LangChain ConversationBufferMemory wrapper
│   ├── rag_pipeline.py                 # Grounded RAG chain & hallucination guard
│   └── evaluator.py                    # RAGAS evaluation & hallucination test suite
├── sample_docs/                        # 5 Code A Nova demo knowledge base PDFs
│   ├── CodeANova_Employee_Handbook.pdf
│   ├── CodeANova_IT_Security_Policy.pdf
│   ├── CodeANova_Benefits_and_Leave_Policy.pdf
│   ├── CodeANova_Remote_Work_Guidelines.pdf
│   └── CodeANova_Product_FAQ.pdf
├── scripts/
│   ├── generate_sample_docs.py         # Generates sample PDFs with ReportLab
│   └── run_eval.py                     # CLI evaluation runner
├── reports/
│   ├── ragas_evaluation_report.md      # Generated evaluation summary
│   └── ragas_evaluation_results.json   # Raw benchmark metrics
├── tests/
│   └── test_pipeline.py                # Pytest unit & integration tests
└── docs/
    └── DEMO_SCRIPT.md                  # 3-minute demo video storyboard
```

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
```bash
copy .env.example .env
```
Add your `OPENAI_API_KEY` or `HUGGINGFACEHUB_API_TOKEN` inside `.env` (never hardcode keys in source code). If no key is provided, IntelliBot automatically runs in **Grounded Extractive Mode** with zero hallucinations.

### 3. Generate Sample PDFs *(already included)*
```bash
python scripts/generate_sample_docs.py
```

### 4. Launch the Streamlit App
```bash
streamlit run app.py
```
Click **Load Samples** in the sidebar to ingest all 5 Code A Nova PDFs, then start asking questions!

### 5. Run Evaluation Report & Tests
```bash
python scripts/run_eval.py
pytest -v
```

---

## Sample Knowledge Base (5 PDFs)

| File | Topics Covered |
| :--- | :--- |
| `CodeANova_Employee_Handbook.pdf` | Core working hours, onboarding, probation, conduct, contacts |
| `CodeANova_IT_Security_Policy.pdf` | Password policy, MFA, data tiers, breach reporting, device security |
| `CodeANova_Benefits_and_Leave_Policy.pdf` | Annual leave, sick leave, parental leave, health & L&D budget |
| `CodeANova_Remote_Work_Guidelines.pdf` | Hybrid model, $1,200 setup stipend, internet allowance, focus blocks |
| `CodeANova_Product_FAQ.pdf` | IntelliCloud plans, pricing, 99.95% SLA, SOC 2 / GDPR compliance |

---

## Streamlit Cloud Deployment

1. Push this repository to GitHub (`.env` and `data/chroma_db/` are git-ignored).
2. Connect the repo in **Streamlit Community Cloud** with main file `app.py`.
3. Add `OPENAI_API_KEY` (optional) under **App Settings → Secrets**.

---

## Security & Constraints

- API keys are loaded strictly from `.env` / environment variables via `python-dotenv`.
- Retrieval latency is benchmarked well under the **2,000 ms** budget per query.
- Unrelated / out-of-scope questions trigger the hallucination fallback instead of answering from external knowledge.
- See [reports/ragas_evaluation_report.md](reports/ragas_evaluation_report.md) for the latest benchmark metrics and [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the demo video walkthrough.
