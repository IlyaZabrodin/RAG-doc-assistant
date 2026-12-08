"""Score the retrieved question–chunk pairs with a cross-encoder."""

from sentence_transformers import CrossEncoder

from ragdoc.schemas import ScoredChunk

RERANKER_BATCH_SIZE = 16
RERANKER_MAX_LENGTH = 512


class CrossEncoderReranker:
    def __init__(self, model: str, device: str, revision: str | None = None) -> None:
        self._model = CrossEncoder(
            model, device=device, revision=revision, max_length=RERANKER_MAX_LENGTH,
        )

    def rank(self, question: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        if not chunks:
            return []
        scores = self._model.predict(
            [(question, chunk.text) for chunk in chunks],
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False,
        )
        ranked = [
            chunk.model_copy(update={"score": float(score)})
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        return sorted(ranked, key=lambda chunk: chunk.score, reverse=True)
