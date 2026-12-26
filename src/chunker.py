"""Recursive text chunking pipeline built on LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from src.document_loader import LoadedDocument

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment,misc]


@dataclass
class TextChunk:
    """Single chunk ready for embedding and vector indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int] = field(default_factory=dict)


def _fallback_recursive_split(
    text: str, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Pure-Python fallback splitter used only if langchain_text_splitters is absent."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        slice_text = text[start:end]
        if end < len(text):
            for sep in ("\n\n", "\n", ". ", " "):
                idx = slice_text.rfind(sep)
                if idx > chunk_size // 3:
                    end = start + idx + len(sep)
                    slice_text = text[start:end]
                    break
        cleaned = slice_text.strip()
        if cleaned:
            chunks.append(cleaned)
        if end >= len(text):
            break
        start = max(start + step, end - chunk_overlap)
    return chunks


def chunk_documents(
    documents: Iterable[LoadedDocument],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Split LoadedDocument entries into overlapping chunks with stable IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    splitter = None
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            is_separator_regex=False,
        )

    chunks: list[TextChunk] = []
    for doc in documents:
        if not doc.text or not doc.text.strip():
            continue
        if splitter is not None:
            parts = splitter.split_text(doc.text)
        else:
            parts = _fallback_recursive_split(doc.text, chunk_size, chunk_overlap)

        doc_hash = str(doc.metadata.get("doc_hash", "doc"))
        page = doc.metadata.get("page", 1)
        source = str(doc.metadata.get("source", "unknown"))

        for idx, part in enumerate(parts):
            cleaned = part.strip()
            if not cleaned:
                continue
            chunk_id = f"{doc_hash}_p{page}_c{idx}"
            meta: dict[str, str | int] = dict(doc.metadata)
            meta["chunk_index"] = idx
            meta["char_count"] = len(cleaned)
            meta["source"] = source
            chunks.append(TextChunk(chunk_id=chunk_id, text=cleaned, metadata=meta))

    return chunks
