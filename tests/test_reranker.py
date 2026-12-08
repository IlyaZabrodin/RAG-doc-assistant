from unittest.mock import Mock

from ragdoc.pipeline import RAGPipeline
from ragdoc.reranker import CrossEncoderReranker
from ragdoc.schemas import ScoredChunk


def chunk(n: int) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=str(n), doc_id="doc", source="page.md", page=n, text=f"Passage {n}", score=0.1,
    )


def test_cross_encoder_ranks_question_chunk_pairs_and_keeps_source_metadata(monkeypatch):
    model = Mock()
    model.predict.return_value = [-0.5, 0.9, 0.9]
    monkeypatch.setattr("ragdoc.reranker.CrossEncoder", Mock(return_value=model))
    reranker = CrossEncoderReranker("example", "cpu")
    original = [chunk(n) for n in range(1, 4)]

    ranked = reranker.rank("question", original)

    assert model.predict.call_args.args[0] == [
        ("question", c.text) for c in original
    ]
    assert [c.page for c in ranked] == [2, 3, 1]
    assert [c.source for c in ranked] == ["page.md"] * 3
    assert all(c.score == 0.1 for c in original)
    assert not reranker.rank("question", [])
    model.predict.assert_called_once()


def test_hybrid_reranks_the_whole_pool_before_cutting_to_top_four(monkeypatch):
    pool = [chunk(n) for n in range(1, 21)]
    reranker = Mock()
    reranker.rank.return_value = pool[::-1]
    pipeline = RAGPipeline(
        Mock(), Mock(), Mock(), Mock(), retrieval_mode="hybrid", reranker=reranker,
    )
    retrieve_rrf = Mock(return_value=pool)
    monkeypatch.setattr(pipeline, "retrieve_rrf", retrieve_rrf)

    ranked = pipeline.retrieve("question")

    retrieve_rrf.assert_called_once_with("question", 20)
    reranker.rank.assert_called_once_with("question", pool)
    assert [c.chunk_id for c in ranked] == ["20", "19", "18", "17"]
