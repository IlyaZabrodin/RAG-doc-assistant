"""Data models shared across ingestion, retrieval, API and evaluation.

One set of Pydantic models is used everywhere so there is a single,
typed contract between layers instead of loose dicts.
"""

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A logical unit of loaded text.

    For PDFs each *page* becomes its own Document so that citations
    can point to an exact page number.
    """

    doc_id: str
    source: str  # original file name, e.g. "handbook.pdf"
    text: str
    page: int | None = None  # 1-based page number; None for txt/md


class Chunk(BaseModel):
    """A retrievable piece of a Document (what actually gets embedded)."""

    chunk_id: str
    doc_id: str
    source: str
    page: int | None = None
    text: str


class ScoredChunk(Chunk):
    """Ranked chunk with a score in the active retriever's units."""

    score: float


class SourceRef(BaseModel):
    """A citation shown to the user next to the answer."""

    ref: int = Field(description="Citation number used in the answer, e.g. [1]")
    source: str
    page: int | None = None
    score: float
    text: str = Field(description="Full chunk text (used by UI preview and evaluation)")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceRef]


class IngestResponse(BaseModel):
    files: list[str]
    chunks_indexed: int


class StatsResponse(BaseModel):
    collection: str
    points_count: int
    retrieval_mode: str
    top_k: int
    reranker_enabled: bool
    embedding_model: str
    llm_provider: str
    llm_model: str
