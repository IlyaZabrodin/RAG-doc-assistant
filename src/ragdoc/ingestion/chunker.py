"""Recursive character chunker.

Why a custom implementation instead of LangChain's splitter:
the algorithm is ~80 lines, has zero extra dependencies, and every line
is explainable in a code review. The strategy is the standard one:

1. Try to split text by the "strongest" separator (paragraph break).
2. Any piece still longer than ``chunk_size`` is split again with the
   next separator (line break -> sentence -> word), recursively.
3. Small pieces are then greedily merged back into chunks of up to
   ``chunk_size`` characters, with the tail of the previous chunk
   prepended as ``chunk_overlap`` so context is not lost at boundaries.

``chunk_size`` is a soft limit: a chunk may exceed it by at most
``chunk_overlap`` characters because of the overlap tail.
"""

import uuid

from ragdoc.schemas import Chunk, Document

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


class RecursiveChunker:
    """Splits Documents into overlapping chunks along natural boundaries."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    # ---------- public API ----------

    def split_text(self, text: str) -> list[str]:
        """Split raw text into chunk strings."""
        text = text.strip()
        if not text:
            return []
        pieces = self._split(text, list(self.separators))
        return self._merge(pieces)

    def split_documents(self, docs: list[Document]) -> list[Chunk]:
        """Split Documents into Chunks, preserving source metadata."""
        chunks: list[Chunk] = []
        for doc in docs:
            for text in self.split_text(doc.text):
                chunks.append(
                    Chunk(
                        chunk_id=uuid.uuid4().hex,
                        doc_id=doc.doc_id,
                        source=doc.source,
                        page=doc.page,
                        text=text,
                    )
                )
        return chunks

    # ---------- internals ----------

    def _split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split ``text`` until every piece fits chunk_size."""
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            # No natural boundary left — hard-cut by characters (rare case:
            # e.g. a single "word" longer than chunk_size).
            step = self.chunk_size - self.chunk_overlap
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        sep, rest = separators[0], separators[1:]
        parts = text.split(sep)
        pieces: list[str] = []
        for i, part in enumerate(parts):
            # Re-attach the separator so no characters are lost on join.
            piece = part + (sep if i < len(parts) - 1 else "")
            if len(piece) > self.chunk_size:
                pieces.extend(self._split(piece, rest))
            else:
                pieces.append(piece)
        return pieces

    def _merge(self, pieces: list[str]) -> list[str]:
        """Greedily pack pieces into chunks, adding overlap between them."""
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            if len(current) + len(piece) <= self.chunk_size:
                current += piece
                continue
            if current.strip():
                chunks.append(current.strip())
            # Overlap: carry the tail of the finished chunk into the next one
            # so a fact split across the boundary stays retrievable.
            tail = current[-self.chunk_overlap :] if self.chunk_overlap else ""
            current = tail + piece
        if current.strip():
            chunks.append(current.strip())
        return chunks
