"""Qdrant vector store adapter.

All Qdrant specifics live here; the rest of the codebase talks in terms
of Chunk/ScoredChunk. Swapping the vector DB means rewriting one file.
"""

import logging
from collections.abc import Iterator

from qdrant_client import QdrantClient, models

from ragdoc.schemas import Chunk, ScoredChunk

logger = logging.getLogger(__name__)


class QdrantStore:
    """CRUD + search over a single Qdrant collection."""

    def __init__(self, url: str, collection: str, vector_size: int) -> None:
        self._client = QdrantClient(url=url)
        self.collection = collection
        self.vector_size = vector_size

    def ensure_collection(self, recreate: bool = False) -> None:
        """Create the collection if missing; optionally drop and recreate it."""
        exists = self._client.collection_exists(self.collection)
        if exists and recreate:
            logger.info("Dropping collection %s", self.collection)
            self._client.delete_collection(self.collection)
            exists = False
        if not exists:
            logger.info("Creating collection %s (dim=%d)", self.collection, self.vector_size)
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insert chunks with their embeddings. Idempotent per chunk_id."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        points = [
            models.PointStruct(
                id=chunk.chunk_id,  # uuid hex is a valid Qdrant point id
                vector=vector,
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page,
                    "doc_id": chunk.doc_id,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        # Batch upserts to keep request sizes reasonable for large documents.
        batch_size = 128
        for i in range(0, len(points), batch_size):
            self._client.upsert(
                collection_name=self.collection,
                points=points[i : i + batch_size],
            )
        logger.info("Upserted %d chunks into %s", len(points), self.collection)

    def search(self, vector: list[float], top_k: int) -> list[ScoredChunk]:
        """Return the top_k most similar chunks (cosine similarity)."""
        result = self._client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        chunks: list[ScoredChunk] = []
        for point in result.points:
            payload = point.payload or {}
            chunks.append(
                ScoredChunk(
                    chunk_id=str(point.id),
                    doc_id=payload.get("doc_id", ""),
                    source=payload.get("source", "unknown"),
                    page=payload.get("page"),
                    text=payload.get("text", ""),
                    score=point.score,
                )
            )
        return chunks

    def count(self) -> int:
        """Number of indexed chunks (0 if the collection does not exist yet)."""
        if not self._client.collection_exists(self.collection):
            return 0
        return self._client.count(self.collection, exact=True).count

    def iter_chunks(self) -> Iterator[Chunk]:
        """Read lexical candidates from the same collection as dense search."""
        if not self._client.collection_exists(self.collection):
            return
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection, offset=offset, limit=256, with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                yield Chunk(
                    chunk_id=str(point.id),
                    doc_id=payload.get("doc_id", ""),
                    source=payload.get("source", "unknown"),
                    page=payload.get("page"),
                    text=payload.get("text", ""),
                )
            if offset is None:
                break
