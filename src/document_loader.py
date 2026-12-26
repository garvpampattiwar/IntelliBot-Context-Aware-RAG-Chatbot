"""PDF and TXT document loader powered by PyMuPDF (fitz).

Handles corrupt, encrypted, empty, or unsupported files gracefully without crashing.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Sequence

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB hard limit


@dataclass
class LoadedDocument:
    """Represents one extracted page (PDF) or text file (TXT)."""

    text: str
    metadata: dict[str, str | int] = field(default_factory=dict)


@dataclass
class IngestionFileResult:
    """Outcome summary for loading a single file."""

    filename: str
    success: bool
    documents: list[LoadedDocument] = field(default_factory=list)
    pages: int = 0
    error: str | None = None
    content_hash: str = ""


def _clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraph breaks."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _decode_pdf_literal(raw: bytes) -> str:
    """Decode common escape sequences inside a PDF literal string `(...)`."""
    out = bytearray()
    i = 0
    n = len(raw)
    escapes = {
        ord("n"): ord("\n"),
        ord("r"): ord("\r"),
        ord("t"): ord("\t"),
        ord("b"): ord("\b"),
        ord("f"): ord("\f"),
        ord("("): ord("("),
        ord(")"): ord(")"),
        ord("\\"): ord("\\"),
    }
    while i < n:
        ch = raw[i]
        if ch == ord("\\") and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = bytes([nxt])
                j = i + 2
                while j < n and len(oct_digits) < 3 and 48 <= raw[j] <= 55:
                    oct_digits += bytes([raw[j]])
                    j += 1
                out.append(int(oct_digits, 8) & 0xFF)
                i = j
                continue
            if nxt in (ord("\r"), ord("\n")):
                i += 2
                if i < n and nxt == ord("\r") and raw[i] == ord("\n"):
                    i += 1
                continue
        out.append(ch)
        i += 1
    return out.decode("cp1252", errors="ignore")


def _extract_text_from_pdf_ops(content: bytes) -> str:
    """Extract text from PDF content-stream Tj / TJ / ' operators."""
    parts: list[str] = []
    # Match TJ arrays or single literal Tj strings
    token_re = re.compile(rb"\((?:\\.|[^\\)])*\)\s*Tj|\[(?:\\.|[^\]])*?\]\s*TJ|T\*|Td|TD", re.S)
    str_re = re.compile(rb"\(((?:\\.|[^\\)])*)\)", re.S)
    for match in token_re.finditer(content):
        tok = match.group(0)
        if tok in (b"T*", b"Td", b"TD"):
            parts.append("\n")
        elif tok.endswith(b"Tj"):
            m = str_re.search(tok)
            if m:
                parts.append(_decode_pdf_literal(m.group(1)))
                parts.append(" ")
        elif tok.endswith(b"TJ"):
            for m in str_re.finditer(tok):
                parts.append(_decode_pdf_literal(m.group(1)))
            parts.append(" ")
    return _clean_text("".join(parts))


def _load_pdf_bytes_stdlib_fallback(data: bytes, filename: str, content_hash: str) -> IngestionFileResult:
    """Pure-Python fallback PDF text extractor used only when PyMuPDF is not yet installed.

    Supports standard uncompressed, FlateDecode, and ASCII85+FlateDecode text streams
    (e.g., ReportLab PDFs). Install PyMuPDF (`pip install PyMuPDF`) for full PDF support.
    """
    import base64
    import zlib

    if not data.startswith(b"%PDF-"):
        return IngestionFileResult(
            filename=filename,
            success=False,
            error="Corrupt or invalid PDF header.",
        )

    if b"/Encrypt" in data:
        return IngestionFileResult(
            filename=filename,
            success=False,
            error="PDF is password-protected/encrypted and cannot be parsed.",
        )

    documents: list[LoadedDocument] = []
    stream_re = re.compile(rb"(<<.*?>>)\s*stream\r?\n(.*?)endstream", re.S)

    for match in stream_re.finditer(data):
        header, raw_stream = match.group(1), match.group(2).strip(b"\r\n")
        decoded: bytes | None = None
        if b"/ASCII85Decode" in header and b"/FlateDecode" in header:
            try:
                step = base64.a85decode(raw_stream, adobe=True)
                decoded = zlib.decompress(step)
            except Exception:  # noqa: BLE001
                continue
        elif b"/FlateDecode" in header:
            try:
                decoded = zlib.decompress(raw_stream)
            except Exception:  # noqa: BLE001
                continue
        else:
            decoded = raw_stream

        if not decoded or b"BT" not in decoded or b"ET" not in decoded:
            continue

        extracted = _extract_text_from_pdf_ops(decoded)
        if len(extracted) >= 15:
            page_num = len(documents) + 1
            documents.append(
                LoadedDocument(
                    text=extracted,
                    metadata={
                        "source": filename,
                        "file_type": "pdf",
                        "page": page_num,
                        "total_pages": page_num,
                        "doc_hash": content_hash,
                    },
                )
            )

    if not documents:
        return IngestionFileResult(
            filename=filename,
            success=False,
            error=(
                "Unable to extract text from PDF with fallback parser. "
                "Install PyMuPDF (`pip install PyMuPDF`) for full PDF support."
            ),
        )

    total = len(documents)
    for doc in documents:
        doc.metadata["total_pages"] = total

    return IngestionFileResult(
        filename=filename,
        success=True,
        documents=documents,
        pages=total,
        content_hash=content_hash,
    )


def load_pdf_bytes(data: bytes, filename: str) -> IngestionFileResult:
    """Extract text page-by-page from raw PDF bytes using PyMuPDF (fitz)."""
    if not data:
        return IngestionFileResult(
            filename=filename, success=False, error="File is empty (0 bytes)."
        )

    content_hash = _sha256_bytes(data)

    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        try:
            import fitz  # legacy PyMuPDF alias
        except ImportError:
            logger.info("PyMuPDF (fitz) not installed; using stdlib PDF fallback parser.")
            return _load_pdf_bytes_stdlib_fallback(data, filename, content_hash)

    documents: list[LoadedDocument] = []

    try:
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                return IngestionFileResult(
                    filename=filename,
                    success=False,
                    error="PDF is password-protected/encrypted and cannot be parsed.",
                )

            page_count = len(pdf)
            if page_count == 0:
                return IngestionFileResult(
                    filename=filename,
                    success=False,
                    error="PDF contains 0 pages.",
                )

            for page_index in range(page_count):
                try:
                    page = pdf.load_page(page_index)
                    raw_text = page.get_text("text") or ""
                except Exception as page_exc:  # noqa: BLE001
                    logger.warning(
                        "Failed extracting page %d of %s: %s",
                        page_index + 1,
                        filename,
                        page_exc,
                    )
                    continue

                cleaned = _clean_text(raw_text)
                if cleaned:
                    documents.append(
                        LoadedDocument(
                            text=cleaned,
                            metadata={
                                "source": filename,
                                "file_type": "pdf",
                                "page": page_index + 1,
                                "total_pages": page_count,
                                "doc_hash": content_hash,
                            },
                        )
                    )

            if not documents:
                return IngestionFileResult(
                    filename=filename,
                    success=False,
                    pages=page_count,
                    error=(
                        "No extractable text found in PDF (it may contain only "
                        "scanned images without OCR)."
                    ),
                )

            return IngestionFileResult(
                filename=filename,
                success=True,
                documents=documents,
                pages=page_count,
                content_hash=content_hash,
            )

    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed parsing PDF '%s': %s", filename, exc)
        return IngestionFileResult(
            filename=filename,
            success=False,
            error=f"Corrupt or unreadable PDF: {exc}",
        )


def load_txt_bytes(data: bytes, filename: str) -> IngestionFileResult:
    """Decode TXT file bytes safely across UTF-8 and common encodings."""
    if not data:
        return IngestionFileResult(
            filename=filename, success=False, error="File is empty (0 bytes)."
        )

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        return IngestionFileResult(
            filename=filename,
            success=False,
            error="Unable to decode text file encoding.",
        )

    cleaned = _clean_text(decoded)
    if not cleaned:
        return IngestionFileResult(
            filename=filename,
            success=False,
            error="Text file contains only whitespace.",
        )

    content_hash = _sha256_bytes(data)
    doc = LoadedDocument(
        text=cleaned,
        metadata={
            "source": filename,
            "file_type": "txt",
            "page": 1,
            "total_pages": 1,
            "doc_hash": content_hash,
        },
    )
    return IngestionFileResult(
        filename=filename,
        success=True,
        documents=[doc],
        pages=1,
        content_hash=content_hash,
    )


def load_bytes(data: bytes, filename: str, max_bytes: int = MAX_FILE_SIZE_BYTES) -> IngestionFileResult:
    """Dispatch document parsing by extension with size & error validation."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return IngestionFileResult(
            filename=filename,
            success=False,
            error=f"Unsupported file type '{ext}'. Allowed formats: PDF, TXT.",
        )
    if len(data) == 0:
        return IngestionFileResult(
            filename=filename,
            success=False,
            error="File is empty (0 bytes).",
        )
    if len(data) > max_bytes:
        size_mb = len(data) / (1024 * 1024)
        limit_mb = max_bytes / (1024 * 1024)
        return IngestionFileResult(
            filename=filename,
            success=False,
            error=f"File is too large ({size_mb:.1f} MB). Maximum allowed size is {limit_mb:.0f} MB.",
        )
    if ext == ".pdf":
        return load_pdf_bytes(data, filename)
    return load_txt_bytes(data, filename)


def load_file(path: str | Path) -> IngestionFileResult:
    """Read and parse a PDF or TXT file from disk."""
    file_path = Path(path)
    if not file_path.exists():
        return IngestionFileResult(
            filename=file_path.name,
            success=False,
            error=f"File not found: {file_path}",
        )
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        return IngestionFileResult(
            filename=file_path.name,
            success=False,
            error=f"Could not read file: {exc}",
        )
    return load_bytes(data, file_path.name)


def load_uploaded_file(
    uploaded: BinaryIO,
    filename: str,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> IngestionFileResult:
    """Read and parse a file-like object (e.g., Streamlit UploadedFile) safely."""
    reported_size = getattr(uploaded, "size", None)
    if isinstance(reported_size, (int, float)) and reported_size > max_bytes:
        size_mb = reported_size / (1024 * 1024)
        limit_mb = max_bytes / (1024 * 1024)
        return IngestionFileResult(
            filename=filename,
            success=False,
            error=f"File is too large ({size_mb:.1f} MB). Maximum allowed size is {limit_mb:.0f} MB.",
        )
    try:
        data = uploaded.read()
        if hasattr(uploaded, "seek"):
            uploaded.seek(0)
    except Exception as exc:  # noqa: BLE001
        return IngestionFileResult(
            filename=filename,
            success=False,
            error=f"Failed reading uploaded stream: {exc}",
        )
    return load_bytes(data, filename, max_bytes=max_bytes)


def load_directory(directory: str | Path) -> list[IngestionFileResult]:
    """Load all supported PDF/TXT files in a directory sorted by filename."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        return []
    files: Sequence[Path] = sorted(
        p
        for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return [load_file(f) for f in files]
