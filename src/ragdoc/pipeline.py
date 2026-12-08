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
from ragdoc.reranker import CrossEncoderReranker
from ragdoc.retrieval import RRF_POOL_SIZE, BM25Index, RetrievalMode, reciprocal_rank_fusion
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
        retrieval_mode: RetrievalMode = "dense",
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        if reranker is not None and retrieval_mode != "hybrid":
            raise ValueError("The reranker requires hybrid retrieval")
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.chunker = chunker
        self.top_k = top_k
        self.retrieval_mode = retrieval_mode
        self.reranker = reranker

    @classmethod
    def from_settings(cls, settings: Settings, collection: str | None = None) -> "RAGPipeline":
        """Build a fully wired pipeline from configuration.

        ``collection`` override lets the evaluation script create isolated
        collections per experiment without touching the main index.
        """
        if settings.reranker_model and settings.retrieval_mode != "hybrid":
            raise ValueError("RAG_RERANKER_MODEL requires RAG_RETRIEVAL_MODE=hybrid")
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
            retrieval_mode=settings.retrieval_mode,
            reranker=CrossEncoderReranker(
                settings.reranker_model, settings.embedding_device, settings.reranker_revision,
            ) if settings.reranker_model else None,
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
        """Return ranked chunks without running the language model."""
        limit = top_k or self.top_k
        if self.retrieval_mode == "bm25":
            return self.retrieve_bm25(question, limit)
        if self.retrieval_mode == "hybrid":
            if self.reranker is not None:
                pool = self.retrieve_rrf(question, RRF_POOL_SIZE)
                return self.reranker.rank(question, pool)[:limit]
            return self.retrieve_rrf(question, limit)
        return self.retrieve_dense(question, limit)

    def retrieve_rrf(self, question: str, top_k: int) -> list[ScoredChunk]:
        pool_size = max(top_k, RRF_POOL_SIZE)
        return reciprocal_rank_fusion(
            self.retrieve_dense(question, pool_size),
            self.retrieve_bm25(question, pool_size),
            top_k,
        )

    def retrieve_dense(self, question: str, top_k: int) -> list[ScoredChunk]:
        vector = self.embedder.embed_query(question)
        return self.store.search(vector, top_k)

    def retrieve_bm25(self, question: str, top_k: int) -> list[ScoredChunk]:
        return BM25Index(self.store.iter_chunks()).search(question, top_k)

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        """Full RAG round-trip: retrieve -> prompt -> generate -> cite."""
        return self.answer_from_chunks(question, self.retrieve(question, top_k))

    def answer_from_chunks(self, question: str, chunks: list[ScoredChunk]) -> AskResponse:
        """Generate from an already retrieved ranking, keeping citation order."""
        if not chunks:
            if self.retrieval_mode == "bm25" and self.store.count():
                return AskResponse(
                    answer="I couldn't find relevant passages in the indexed documents.",
                    sources=[],
                )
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
