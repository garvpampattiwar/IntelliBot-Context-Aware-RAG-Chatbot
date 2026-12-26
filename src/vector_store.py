"""Persistent vector database backed by ChromaDB with cosine similarity scoring.

Includes a persistent JSON/NumPy cosine-store fallback if ChromaDB is unavailable
so the app remains runnable in constrained environments.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.chunker import TextChunk
from src.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Single retrieved chunk paired with its cosine similarity score."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]
    score: float  # Cosine similarity in [-1, 1], typically [0, 1]


class VectorStore:
    """Persistent vector store using ChromaDB cosine HNSW index (with local fallback)."""

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.base_collection_name = collection_name
        self.embedding_provider = embedding_provider
        self._dim_tag = f"d{embedding_provider.dimension}"
        self.collection_name = f"{collection_name}_{self._dim_tag}"
        self._backend = "json"
        self._client = None
        self._collection = None
        self._fallback_file = self.persist_dir / f"{self.collection_name}.json"
        self._fallback_records: list[dict] = []

        self._init_store()

    def _init_store(self) -> None:
        try:
            import chromadb

            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_backend": self.embedding_provider.name,
                },
            )
            self._backend = "chromadb"
            logger.info(
                "Initialized ChromaDB collection '%s' at %s",
                self.collection_name,
                self.persist_dir,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "ChromaDB unavailable (%s); using persistent JSON cosine index.", exc
            )
            self._backend = "json"
            self._load_fallback()

    @property
    def backend_name(self) -> str:
        return "ChromaDB (persistent, cosine)" if self._backend == "chromadb" else "Local Cosine Store (persistent JSON)"

    def _load_fallback(self) -> None:
        if self._fallback_file.exists():
            try:
                self._fallback_records = json.loads(
                    self._fallback_file.read_text(encoding="utf-8")
                )
            except Exception:  # noqa: BLE001
                self._fallback_records = []
        else:
            self._fallback_records = []

    def _save_fallback(self) -> None:
        self._fallback_file.write_text(
            json.dumps(self._fallback_records, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_chunks(self, chunks: Sequence[TextChunk]) -> int:
        """Embed and upsert chunks idempotently. Returns number of chunks upserted."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in c.metadata.items()}
            for c in chunks
        ]
        embeddings = self.embedding_provider.embed_documents(texts)

        if self._backend == "chromadb" and self._collection is not None:
            # Upsert in safe batches
            batch_size = 128
            for start in range(0, len(chunks), batch_size):
                end = start + batch_size
                self._collection.upsert(
                    ids=ids[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                    embeddings=embeddings[start:end],
                )
        else:
            by_id = {rec["id"]: rec for rec in self._fallback_records}
            for cid, text, meta, emb in zip(ids, texts, metadatas, embeddings):
                by_id[cid] = {
                    "id": cid,
                    "document": text,
                    "metadata": meta,
                    "embedding": emb,
                }
            self._fallback_records = list(by_id.values())
            self._save_fallback()

        return len(chunks)

    def similarity_search(
        self, query: str, top_k: int = 4
    ) -> tuple[list[RetrievedChunk], float]:
        """Search top-K chunks by cosine similarity.

        Returns (results, elapsed_ms).
        """
        t0 = time.perf_counter()
        total = self.count()
        if total == 0 or not query.strip():
            return [], (time.perf_counter() - t0) * 1000.0

        k = max(1, min(top_k, total))
        query_vec = self.embedding_provider.embed_query(query)
        results: list[RetrievedChunk] = []

        if self._backend == "chromadb" and self._collection is not None:
            raw = self._collection.query(
                query_embeddings=[query_vec],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            ids = raw.get("ids", [[]])[0]
            docs = raw.get("documents", [[]])[0]
            metas = raw.get("metadatas", [[]])[0]
            dists = raw.get("distances", [[]])[0]
            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                # Chroma cosine distance = 1 - cosine_similarity
                score = float(max(-1.0, min(1.0, 1.0 - float(dist))))
                results.append(
                    RetrievedChunk(
                        chunk_id=str(cid),
                        text=str(doc),
                        metadata=dict(meta or {}),
                        score=round(score, 4),
                    )
                )
        else:
            q = np.asarray(query_vec, dtype=np.float32)
            q_norm = float(np.linalg.norm(q))
            scored: list[tuple[float, dict]] = []
            for rec in self._fallback_records:
                e = np.asarray(rec["embedding"], dtype=np.float32)
                e_norm = float(np.linalg.norm(e))
                sim = float(np.dot(q, e) / (q_norm * e_norm)) if (q_norm > 0 and e_norm > 0) else 0.0
                scored.append((sim, rec))
            scored.sort(key=lambda item: item[0], reverse=True)
            for sim, rec in scored[:k]:
                results.append(
                    RetrievedChunk(
                        chunk_id=str(rec["id"]),
                        text=str(rec["document"]),
                        metadata=dict(rec.get("metadata", {})),
                        score=round(max(-1.0, min(1.0, sim)), 4),
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, round(elapsed_ms, 2)

    def count(self) -> int:
        if self._backend == "chromadb" and self._collection is not None:
            return int(self._collection.count())
        return len(self._fallback_records)

    def existing_hashes(self) -> set[str]:
        """Return the set of content hashes currently indexed in the store."""
        hashes: set[str] = set()
        metadatas: list[dict] = []
        if self._backend == "chromadb" and self._collection is not None:
            if self._collection.count() > 0:
                payload = self._collection.get(include=["metadatas"])
                metadatas = payload.get("metadatas") or []
        else:
            metadatas = [r.get("metadata", {}) for r in self._fallback_records]

        for meta in metadatas:
            h = meta.get("doc_hash")
            if h:
                hashes.add(str(h))
        return hashes

    def has_doc_hash(self, doc_hash: str) -> bool:
        """Check whether a document with the given content hash is already indexed."""
        if not doc_hash:
            return False
        return doc_hash in self.existing_hashes()

    def list_sources(self) -> list[dict[str, str | int]]:
        """Summarize indexed documents with chunk counts and page counts."""
        stats: dict[str, dict[str, str | int]] = {}
        metadatas: list[dict] = []

        if self._backend == "chromadb" and self._collection is not None:
            if self._collection.count() > 0:
                payload = self._collection.get(include=["metadatas"])
                metadatas = payload.get("metadatas") or []
        else:
            metadatas = [r.get("metadata", {}) for r in self._fallback_records]

        for meta in metadatas:
            src = str(meta.get("source", "unknown"))
            entry = stats.get(src)
            if entry is None:
                stats[src] = {
                    "source": src,
                    "file_type": str(meta.get("file_type", "unknown")).upper(),
                    "pages": int(meta.get("total_pages", 1)),
                    "chunks": 1,
                }
            else:
                entry["chunks"] = int(entry["chunks"]) + 1

        return sorted(stats.values(), key=lambda item: str(item["source"]))

    def delete_source(self, source_name: str) -> int:
        """Delete all chunks belonging to a given source filename."""
        before = self.count()
        if self._backend == "chromadb" and self._collection is not None:
            self._collection.delete(where={"source": source_name})
        else:
            self._fallback_records = [
                r
                for r in self._fallback_records
                if r.get("metadata", {}).get("source") != source_name
            ]
            self._save_fallback()
        return max(0, before - self.count())

    def clear(self) -> None:
        """Remove all indexed chunks from the collection."""
        if self._backend == "chromadb" and self._client is not None:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:  # noqa: BLE001
                pass
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_backend": self.embedding_provider.name,
                },
            )
        else:
            self._fallback_records = []
            self._save_fallback()
