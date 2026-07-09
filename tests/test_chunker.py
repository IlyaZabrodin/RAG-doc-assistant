"""Unit tests for the recursive chunker — the most bug-prone piece of RAG."""

import pytest

from ragdoc.ingestion.chunker import RecursiveChunker
from ragdoc.schemas import Document


def make_text(n_paragraphs: int, sentence: str = "Это тестовое предложение. ") -> str:
    paragraph = sentence * 10
    return "\n\n".join(paragraph for _ in range(n_paragraphs))


def test_short_text_is_single_chunk() -> None:
    chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.split_text("Короткий текст.")
    assert chunks == ["Короткий текст."]


def test_empty_text_gives_no_chunks() -> None:
    chunker = RecursiveChunker()
    assert chunker.split_text("   \n\n  ") == []


def test_chunks_respect_soft_size_limit() -> None:
    chunker = RecursiveChunker(chunk_size=300, chunk_overlap=60)
    chunks = chunker.split_text(make_text(10))
    assert len(chunks) > 1
    # chunk_size is a soft limit: overlap tail may add up to chunk_overlap chars.
    assert all(len(c) <= 300 + 60 for c in chunks)


def test_overlap_shares_text_between_neighbours() -> None:
    chunker = RecursiveChunker(chunk_size=300, chunk_overlap=60)
    chunks = chunker.split_text(make_text(10))
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        # The head of each next chunk must appear in the previous chunk.
        head = nxt[:20]
        assert head in prev


def test_no_content_lost() -> None:
    """Every sentence of the input must survive somewhere in the chunks."""
    text = " ".join(f"Факт номер {i}." for i in range(200))
    chunker = RecursiveChunker(chunk_size=250, chunk_overlap=50)
    joined = " ".join(chunker.split_text(text))
    for i in range(200):
        assert f"Факт номер {i}." in joined


def test_long_unbreakable_token_is_hard_cut() -> None:
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.split_text("x" * 500)
    assert all(len(c) <= 120 for c in chunks)
    assert sum(len(c) for c in chunks) >= 500  # nothing lost (overlap allows more)


def test_invalid_overlap_rejected() -> None:
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)


def test_split_documents_preserves_metadata() -> None:
    doc = Document(doc_id="d1", source="handbook.pdf", page=3, text=make_text(5))
    chunker = RecursiveChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.split_documents([doc])
    assert len(chunks) > 1
    assert all(c.source == "handbook.pdf" and c.page == 3 and c.doc_id == "d1" for c in chunks)
    # chunk ids must be unique
    assert len({c.chunk_id for c in chunks}) == len(chunks)
