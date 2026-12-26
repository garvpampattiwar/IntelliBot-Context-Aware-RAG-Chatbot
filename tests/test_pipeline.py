"""Comprehensive pytest suite covering ingestion, chunking, retrieval, refusal, streaming, and errors."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.chunker import chunk_documents
from src.config import Settings
from src.document_loader import (
    MAX_FILE_SIZE_BYTES,
    LoadedDocument,
    load_bytes,
    load_directory,
)
from src.embeddings import LocalHashEmbedding
from src.evaluator import DEFAULT_EVAL_CASES, run_evaluation
from src.memory import SessionMemory
from src.rag_pipeline import FALLBACK_MESSAGE, RAGPipeline, _friendly_api_error
from src.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = ROOT / "sample_docs"


def _make_store(tmp_path: Path) -> VectorStore:
    embedder = LocalHashEmbedding(dimension=512)
    return VectorStore(
        persist_dir=tmp_path / "chroma_test",
        collection_name="test_kb",
        embedding_provider=embedder,
    )


def test_txt_loading_and_chunking():
    raw = (
        "Code A Nova offers 24 days of paid annual leave per year.\n\n"
        "Core working hours are 10:00 AM to 4:00 PM local time Monday through Friday. "
        * 12
    ).encode("utf-8")
    res = load_bytes(raw, "policy.txt")
    assert res.success is True
    assert len(res.documents) == 1
    chunks = chunk_documents(res.documents, chunk_size=250, chunk_overlap=50)
    assert len(chunks) >= 2
    assert all(c.metadata["source"] == "policy.txt" for c in chunks)


def test_empty_corrupt_unsupported_and_oversized_files():
    assert load_bytes(b"", "empty.pdf").success is False
    assert load_bytes(b"   \n\t  ", "blank.txt").success is False
    assert load_bytes(b"%PDF-1.4\nnot-a-real-pdf!!!", "broken.pdf").success is False

    unsupported = load_bytes(b"hello", "notes.docx")
    assert unsupported.success is False
    assert "Unsupported" in (unsupported.error or "")

    oversized = load_bytes(b"a" * (MAX_FILE_SIZE_BYTES + 10), "huge.txt")
    assert oversized.success is False
    assert "too large" in (oversized.error or "").lower()


def test_chunker_validation():
    doc = LoadedDocument(text="hello world", metadata={"source": "a.txt", "page": 1})
    with pytest.raises(ValueError):
        chunk_documents([doc], chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_documents([doc], chunk_size=100, chunk_overlap=100)


def test_memory_buffer_and_clear():
    mem = SessionMemory(max_turns=2)
    mem.add_exchange("Q1", "A1")
    mem.add_exchange("Q2", "A2")
    mem.add_exchange("Q3", "A3")
    assert len(mem) == 2
    assert mem.last_user_query() == "Q3"
    assert "Q2" in mem.format_history()
    mem.clear()
    assert len(mem) == 0


def test_vector_store_persistence_dedup_crud_and_latency(tmp_path: Path):
    store = _make_store(tmp_path)
    doc = LoadedDocument(
        text="IntelliCloud Enterprise guarantees a 99.95% monthly uptime SLA.",
        metadata={
            "source": "faq.txt",
            "file_type": "txt",
            "page": 1,
            "total_pages": 1,
            "doc_hash": "hash_faq_001",
        },
    )
    chunks = chunk_documents([doc], chunk_size=400, chunk_overlap=50)
    store.add_chunks(chunks)
    assert store.count() == 1
    assert store.has_doc_hash("hash_faq_001") is True
    assert store.has_doc_hash("missing_hash") is False

    # Re-upserting identical chunks must NOT duplicate count
    store.add_chunks(chunks)
    assert store.count() == 1

    # Persists across re-opening VectorStore on same directory
    store_reloaded = _make_store(tmp_path)
    assert store_reloaded.count() == 1
    assert store_reloaded.has_doc_hash("hash_faq_001") is True

    hits, elapsed_ms = store_reloaded.similarity_search("uptime SLA guarantee", top_k=1)
    assert len(hits) == 1
    assert hits[0].score > 0.15
    assert elapsed_ms < 2000.0

    assert store_reloaded.delete_source("faq.txt") == 1
    assert store_reloaded.count() == 0


def test_topk_and_similarity_threshold_sliders_affect_retrieval(tmp_path: Path):
    store = _make_store(tmp_path)
    docs = [
        LoadedDocument(
            text=f"Policy section {i}: employees receive annual leave benefits.",
            metadata={"source": f"d{i}.txt", "file_type": "txt", "page": 1, "total_pages": 1, "doc_hash": f"h{i}"},
        )
        for i in range(4)
    ]
    store.add_chunks(chunk_documents(docs, chunk_size=400, chunk_overlap=50))
    pipeline = RAGPipeline(Settings(llm_provider="local"), store)
    mem = SessionMemory()

    r_k1 = pipeline.query("annual leave benefits", mem, top_k=1, similarity_threshold=0.05)
    r_k3 = pipeline.query("annual leave benefits", mem, top_k=3, similarity_threshold=0.05)
    assert len(r_k1.sources) == 1
    assert len(r_k3.sources) == 3

    # Impossibly high threshold must refuse
    r_high = pipeline.query("annual leave benefits", mem, top_k=3, similarity_threshold=0.99)
    assert r_high.fallback_triggered is True
    assert r_high.answer == FALLBACK_MESSAGE


def test_grounded_rag_followup_streaming_and_refusal(tmp_path: Path):
    store = _make_store(tmp_path)
    sample_docs = [
        LoadedDocument(
            text=(
                "Full-time employees receive 24 days of paid annual leave per calendar year, "
                "accrued at 2 days per month. Up to 8 unused days may be carried forward."
            ),
            metadata={"source": "leave.txt", "file_type": "txt", "page": 1, "total_pages": 1, "doc_hash": "lv1"},
        ),
        LoadedDocument(
            text=(
                "New remote employees receive a one-time home office setup stipend of $1,200 "
                "plus a $75 monthly internet reimbursement."
            ),
            metadata={"source": "remote.txt", "file_type": "txt", "page": 1, "total_pages": 1, "doc_hash": "rm1"},
        ),
    ]
    store.add_chunks(chunk_documents(sample_docs, chunk_size=500, chunk_overlap=80))
    pipeline = RAGPipeline(Settings(llm_provider="local", similarity_threshold=0.12), store)
    mem = SessionMemory(max_turns=5)

    # Streamed response yields tokens and includes citation with score
    stream, holder = pipeline.stream_query(
        "How many days of paid annual leave do employees receive?",
        mem,
        token_delay=0.0,
    )
    chunks_out = list(stream)
    assert len(chunks_out) > 1
    r1 = holder["response"]
    assert r1 is not None
    assert r1.fallback_triggered is False
    assert "24 days" in r1.answer
    assert "score:" in r1.answer

    # Follow-up using history
    r2 = pipeline.query("How many unused days can be carried forward?", mem)
    assert r2.fallback_triggered is False
    assert "8" in r2.answer

    # Out-of-scope query must refuse
    r3 = pipeline.query("Who won the FIFA World Cup in 2022?", mem)
    assert r3.fallback_triggered is True
    assert r3.answer == FALLBACK_MESSAGE


def test_friendly_api_errors_and_graceful_fallback(tmp_path: Path):
    assert "401" in _friendly_api_error("OpenAI", RuntimeError("401 Unauthorized invalid api key"))
    assert "429" in _friendly_api_error("OpenAI", RuntimeError("429 Rate limit exceeded"))
    assert "timed out" in _friendly_api_error("OpenAI", TimeoutError("Request timed out"))

    store = _make_store(tmp_path)
    store.add_chunks(
        chunk_documents(
            [
                LoadedDocument(
                    text="Core working hours are 10:00 AM to 4:00 PM local time.",
                    metadata={"source": "hb.txt", "file_type": "txt", "page": 1, "total_pages": 1, "doc_hash": "hb1"},
                )
            ]
        )
    )
    settings = Settings(llm_provider="openai", openai_api_key="sk-fake-key", similarity_threshold=0.10)
    pipeline = RAGPipeline(settings, store)
    with patch.object(pipeline, "_call_openai", side_effect=RuntimeError("429 Rate limit exceeded")):
        resp = pipeline.query("What are the core working hours?", SessionMemory())
        assert resp.notice is not None
        assert "429" in resp.notice
        assert "10:00 AM" in resp.answer


def test_eval_suite_has_20_plus_questions_and_context_recall(tmp_path: Path):
    assert len(DEFAULT_EVAL_CASES) >= 20
    if not SAMPLE_DOCS.exists() or not list(SAMPLE_DOCS.glob("*.pdf")):
        pytest.skip("Sample PDFs not present")
    results = load_directory(SAMPLE_DOCS)
    ok = [r for r in results if r.success]
    all_docs = [doc for r in ok for doc in r.documents]
    store = _make_store(tmp_path)
    store.add_chunks(chunk_documents(all_docs, chunk_size=700, chunk_overlap=120))
    pipeline = RAGPipeline(Settings(llm_provider="local", similarity_threshold=0.12), store)
    summary = run_evaluation(pipeline, use_official_ragas=False)
    assert summary.total_cases >= 20
    assert summary.avg_context_recall >= 0.70
    assert summary.hallucination_refusal_rate == 1.0
    assert summary.avg_retrieval_ms < 2000.0
