"""CLI runner to ingest sample PDFs and produce the RAGAS evaluation report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chunker import chunk_documents
from src.config import get_settings
from src.document_loader import load_directory
from src.embeddings import create_embedding_provider
from src.evaluator import run_evaluation, save_evaluation_reports
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore


def main() -> None:
    settings = get_settings()
    settings.ensure_directories()

    print("1. Loading sample documents...")
    results = load_directory(settings.sample_docs_dir)
    loaded_docs = []
    for res in results:
        if res.success:
            loaded_docs.extend(res.documents)
            print(f"   [OK] {res.filename} ({res.pages} page(s))")
        else:
            print(f"   [ERR] {res.filename}: {res.error}")

    if not loaded_docs:
        print("No sample documents found. Run scripts/generate_sample_docs.py first.")
        sys.exit(1)

    print(f"2. Chunking {len(loaded_docs)} pages (size={settings.chunk_size}, overlap={settings.chunk_overlap})...")
    chunks = chunk_documents(
        loaded_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    print(f"   Created {len(chunks)} overlapping chunks.")

    print("3. Initializing embedding model & vector store...")
    embedder = create_embedding_provider(settings)
    store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_provider=embedder,
    )
    store.clear()
    store.add_chunks(chunks)
    print(f"   Indexed {store.count()} chunks using {embedder.name} -> {store.backend_name}")

    print("4. Running RAGAS evaluation & hallucination resistance tests...")
    pipeline = RAGPipeline(settings=settings, vector_store=store)
    summary = run_evaluation(pipeline)
    json_path, md_path = save_evaluation_reports(summary, settings.reports_dir)

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Mode:                     {summary.mode}")
    print(f"Faithfulness:             {summary.avg_faithfulness:.4f}")
    print(f"Answer Relevancy:         {summary.avg_answer_relevancy:.4f}")
    print(f"Context Precision:        {summary.avg_context_precision:.4f}")
    print(f"Hallucination Refusal:    {summary.hallucination_refusal_rate * 100:.1f}%")
    print(f"Avg Retrieval Latency:    {summary.avg_retrieval_ms:.2f} ms (max {summary.max_retrieval_ms:.2f} ms)")
    print(f"Pass Rate:                {summary.pass_rate * 100:.1f}%")
    print(f"Saved JSON:               {json_path}")
    print(f"Saved Markdown Report:    {md_path}")


if __name__ == "__main__":
    main()
