"""Embedding model wrapper around sentence-transformers.

Handles one subtle but critical detail: E5-family models were trained
with instruction prefixes — documents must be embedded as
``"passage: <text>"`` and queries as ``"query: <text>"``. Forgetting the
prefixes silently degrades retrieval quality by a large margin, which is
exactly the kind of bug the evaluation pipeline is designed to catch.
"""

import logging

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    """Thin, typed wrapper over a sentence-transformers model."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        logger.info("Loading embedding model %s on %s", model_name, device)
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        # E5 models require "query:"/"passage:" prefixes (see module docstring).
        self._is_e5 = "e5" in model_name.lower()

    @property
    def dim(self) -> int:
        """Vector dimensionality (needed to create the Qdrant collection)."""
        # sentence-transformers renamed this method; support both old and new names
        # so the code works across the version range allowed in pyproject.toml.
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        return get_dim()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (passages)."""
        if self._is_e5:
            texts = [f"passage: {t}" for t in texts]
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,  # unit vectors -> cosine == dot product
            batch_size=32,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question."""
        if self._is_e5:
            text = f"query: {text}"
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()
