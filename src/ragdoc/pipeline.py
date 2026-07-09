"""RAGPipeline — the composition root of the system.

Wires together: loaders -> chunker -> embedder -> vector store -> LLM.
Both the API layer and the evaluation script drive this one class, which
guarantees that what you evaluate is exactly what you serve.
"""

import logging
from pathlib import Path

from ragdoc.config import Settings
from ragdoc.embeddings import Embedder
from ragdoc.ingestion import RecursiveChunker, load_path
from ragdoc.llm import BaseLLM, build_llm
from ragdoc.prompts import SYSTEM_PROMPT, build_user_prompt
from ragdoc.schemas import AskResponse, ScoredChunk, SourceRef
from ragdoc.vectorstore import QdrantStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG: ingest documents, answer questions with citations."""

    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        llm: BaseLLM,
        chunker: RecursiveChunker,
        top_k: int = 4,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.chunker = chunker
        self.top_k = top_k

    @classmethod
    def from_settings(cls, settings: Settings, collection: str | None = None) -> "RAGPipeline":
        """Build a fully wired pipeline from configuration.

        ``collection`` override lets the evaluation script create isolated
        collections per experiment without touching the main index.
        """
        embedder = Embedder(settings.embedding_model, device=settings.embedding_device)
        store = QdrantStore(
            url=settings.qdrant_url,
            collection=collection or settings.collection,
            vector_size=embedder.dim,
        )
        chunker = RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        return cls(
            embedder=embedder,
            store=store,
            llm=build_llm(settings),
            chunker=chunker,
            top_k=settings.top_k,
        )

    # ---------- ingestion ----------

    def ingest_path(self, path: Path, recreate: bool = False) -> int:
        """Load, chunk, embed and index a file or directory.

        Returns:
            Number of chunks indexed.
        """
        self.store.ensure_collection(recreate=recreate)
        documents = load_path(path)
        if not documents:
            logger.warning("No text extracted from %s", path)
            return 0
        chunks = self.chunker.split_documents(documents)
        vectors = self.embedder.embed_texts([c.text for c in chunks])
        self.store.upsert(chunks, vectors)
        return len(chunks)

    # ---------- query ----------

    def retrieve(self, question: str, top_k: int | None = None) -> list[ScoredChunk]:
        """Vector search only (exposed separately for evaluation/debugging)."""
        vector = self.embedder.embed_query(question)
        return self.store.search(vector, top_k or self.top_k)

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        """Full RAG round-trip: retrieve -> prompt -> generate -> cite."""
        chunks = self.retrieve(question, top_k)
        if not chunks:
            return AskResponse(
                answer="The index is empty — upload some documents first.",
                sources=[],
            )
        answer = self.llm.generate(
            system=SYSTEM_PROMPT,
            user=build_user_prompt(question, chunks),
        )
        sources = [
            SourceRef(ref=i, source=c.source, page=c.page, score=round(c.score, 4), text=c.text)
            for i, c in enumerate(chunks, start=1)
        ]
        return AskResponse(answer=answer, sources=sources)
