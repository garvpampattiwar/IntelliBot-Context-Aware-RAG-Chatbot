"""Centralized environment-based configuration for IntelliBot.

All API keys and runtime settings are loaded from environment variables / `.env`.
No secrets are ever hardcoded in source files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _clean_secret(value: str | None) -> str:
    """Treat placeholder values from .env.example as unset."""
    if not value:
        return ""
    stripped = value.strip()
    placeholders = (
        "your_openai_api_key_here",
        "your_huggingface_token_here",
        "sk-...",
    )
    if stripped.lower() in placeholders:
        return ""
    return stripped


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    # Paths
    project_root: Path = PROJECT_ROOT
    sample_docs_dir: Path = PROJECT_ROOT / "sample_docs"
    reports_dir: Path = PROJECT_ROOT / "reports"
    chroma_persist_dir: Path = field(
        default_factory=lambda: (
            PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
        ).resolve()
    )
    chroma_collection_name: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "intellibot_kb")
    )

    # API Keys (loaded solely from env)
    openai_api_key: str = field(
        default_factory=lambda: _clean_secret(os.getenv("OPENAI_API_KEY"))
    )
    huggingface_token: str = field(
        default_factory=lambda: _clean_secret(os.getenv("HUGGINGFACEHUB_API_TOKEN"))
    )

    # Providers & Models
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower().strip()
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
    )
    hf_llm_model: str = field(
        default_factory=lambda: os.getenv(
            "HF_LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"
        )
    )
    embedding_provider: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_PROVIDER", "sentence-transformers"
        ).lower().strip()
    )
    sentence_transformer_model: str = field(
        default_factory=lambda: os.getenv(
            "SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"
        )
    )

    # Chunking
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "700")))
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120"))
    )

    # Retrieval
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
    )

    # Memory & Generation
    max_history_turns: int = field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_TURNS", "8"))
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.1"))
    )
    llm_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "600"))
    )

    def resolved_llm_provider(self) -> str:
        """Resolve 'auto' to the best available LLM provider."""
        if self.llm_provider in {"openai", "huggingface", "local"}:
            if self.llm_provider == "openai" and not self.openai_api_key:
                return "local"
            if self.llm_provider == "huggingface" and not self.huggingface_token:
                return "local"
            return self.llm_provider
        if self.openai_api_key:
            return "openai"
        if self.huggingface_token:
            return "huggingface"
        return "local"

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment."""
    return Settings()
