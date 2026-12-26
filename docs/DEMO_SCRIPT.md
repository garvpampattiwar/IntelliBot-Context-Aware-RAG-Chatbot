# IntelliBot — 3-Minute Demo Video Script

Use this storyboard to record Deliverable #6 (Video Demonstration).

## Setup Before Recording
1. Run `streamlit run app.py` and open `http://localhost:8501`.
2. Ensure the knowledge base starts empty so you can show ingestion live (or already loaded).

## Scene-by-Scene Walkthrough

| Time | Action | Narration Talking Points |
| :--- | :--- | :--- |
| **0:00 – 0:25** | Show the IntelliBot hero banner and **Architecture & Docs** tab | Introduce IntelliBot — a context-aware RAG chatbot built for Code A Nova that answers *exclusively* from uploaded PDF/TXT company documents with zero hallucinations. |
| **0:25 – 0:55** | In sidebar, click **Load Samples** (5 Code A Nova PDFs) | Explain the ingestion pipeline: PyMuPDF (`fitz`) parsing → `RecursiveCharacterTextSplitter` (700 chars / 120 overlap) → dense embeddings → persistent ChromaDB cosine vector store. |
| **0:55 – 1:35** | Ask: *"How many days of paid annual leave do employees receive?"* and expand **View Retrieved Context** | Highlight inline citation `[CodeANova_Benefits_and_Leave_Policy.pdf, p.1]`, cosine similarity score, **Grounded** badge, and sub-2s retrieval latency badge. |
| **1:35 – 2:05** | Follow-up turn: *"Can I carry any of them over to next year?"* | Demonstrate multi-turn `ConversationBufferMemory` resolving *"them"* back to annual leave (answer: up to 8 unused days). |
| **2:05 – 2:30** | Ask out-of-scope: *"Who won the FIFA World Cup in 2022?"* | Show the **Fallback Guard** badge triggering cleanly — no internet/world-knowledge leakage or hallucinations. |
| **2:30 – 3:00** | Open **RAGAS Evaluation** tab and show scores | Walk through Faithfulness, Answer Relevancy, Context Precision, 100% Hallucination Refusal Rate, and sub-2s latency compliance. |
