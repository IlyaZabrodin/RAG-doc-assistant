"""Lexical ranking and rank fusion over chunks already stored in Qdrant."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Literal

from ragdoc.schemas import Chunk, ScoredChunk

RetrievalMode = Literal["dense", "bm25", "hybrid"]
RRF_POOL_SIZE = 20
RRF_RANK_CONSTANT = 60
BM25_K1 = 1.2
BM25_B = 0.75
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    # Split identifiers at underscores and punctuation, retaining letters and digits.
    return TOKEN.findall(text.casefold())


def _tie_break(chunk: Chunk) -> tuple[str, int, str, str]:
    return chunk.source, chunk.page or 0, chunk.text, chunk.chunk_id


class BM25Index:
    """BM25 with positive IDF and document length measured in lexical tokens."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self.chunks = list(chunks)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, chunk in enumerate(self.chunks):
            terms = _tokens(chunk.text)
            lengths.append(len(terms))
            for term, freq in Counter(terms).items():
                self.postings[term].append((i, freq))
        mean_length = sum(lengths) / max(1, len(lengths)) or 1.0
        self.length_factors = [
            BM25_K1 * (1 - BM25_B + BM25_B * length / mean_length) for length in lengths
        ]

    def search(self, question: str, top_k: int) -> list[ScoredChunk]:
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(_tokens(question)):
            postings = self.postings.get(term, [])
            df = len(postings)
            idf = math.log1p((len(self.chunks) - df + 0.5) / (df + 0.5))
            for i, freq in postings:
                scores[i] += idf * freq * (BM25_K1 + 1) / (freq + self.length_factors[i])
        indices = sorted(scores, key=lambda i: (-scores[i], _tie_break(self.chunks[i])))
        return [
            ScoredChunk.model_validate({**self.chunks[i].model_dump(), "score": scores[i]})
            for i in indices[:top_k]
        ]


def reciprocal_rank_fusion(
    dense: list[ScoredChunk], lexical: list[ScoredChunk], top_k: int,
) -> list[ScoredChunk]:
    """Combine candidate lists by stable chunk ID with equal branch weights."""
    chunks: dict[str, ScoredChunk] = {}
    scores: dict[str, float] = defaultdict(float)
    for ranking in (dense, lexical):
        for rank, chunk in enumerate(ranking, 1):
            chunks.setdefault(chunk.chunk_id, chunk)
            scores[chunk.chunk_id] += 1 / (RRF_RANK_CONSTANT + rank)
    ids = sorted(chunks, key=lambda chunk_id: (-scores[chunk_id], _tie_break(chunks[chunk_id])))
    return [
        chunks[chunk_id].model_copy(update={"score": scores[chunk_id]})
        for chunk_id in ids[:top_k]
    ]
