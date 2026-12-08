"""Application settings.

Everything is configured via environment variables prefixed with ``RAG_``
(or a local ``.env`` file). This keeps the code identical across
local / Docker / cloud environments — only the env changes.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from ragdoc.retrieval import RetrievalMode


class Settings(BaseSettings):
    """Central configuration for the whole service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        extra="ignore",
    )

    # --- LLM ---
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_timeout_s: float = 180.0

    # --- Embeddings ---
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "cpu"

    # --- Vector store ---
    qdrant_url: str = "http://localhost:6333"
    collection: str = "documents"

    # --- Chunking / retrieval ---
    retrieval_mode: RetrievalMode = "dense"
    reranker_model: str | None = None
    reranker_revision: str | None = None
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4

    # --- Paths ---
    docs_dir: str = "data/docs"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (reads env only once per process)."""
    return Settings()
