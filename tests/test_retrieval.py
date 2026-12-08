import pytest

from ragdoc.retrieval import BM25Index, reciprocal_rank_fusion
from ragdoc.schemas import ScoredChunk


def chunk(chunk_id: str, text: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id, doc_id="doc", source="example.md", page=2, text=text, score=score,
    )


def test_bm25_splits_identifiers_and_skips_nonmatches():
    index = BM25Index([
        chunk("fanout", "read_fan_out_delay_ms replica"),
        chunk("replica", "replica is a copy"),
        chunk("unrelated", "configure named vectors"),
    ])

    ranking = index.search("READ_FAN_OUT_DELAY_MS replica", 10)

    assert [c.chunk_id for c in ranking] == ["fanout", "replica"]
    assert ranking[0].page == 2
    assert not index.search("missing", 10)


def test_rrf_boosts_shared_chunks_and_preserves_citation_metadata():
    shared = chunk("shared", "supports both rankings", score=0.25)
    ranked = reciprocal_rank_fusion(
        [chunk("dense", "dense only", score=0.9), shared],
        [chunk("lexical", "BM25 only", score=12.0), shared.model_copy(update={"score": 5.0})],
        top_k=3,
    )

    assert ranked[0].model_dump(exclude={"score"}) == shared.model_dump(exclude={"score"})
    assert ranked[0].score == pytest.approx(2 / 62)
    assert {c.chunk_id for c in ranked[1:]} == {"dense", "lexical"}
    assert shared.score == 0.25
