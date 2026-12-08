from unittest.mock import Mock

from fastapi.testclient import TestClient

from ragdoc.api.app import create_app
from ragdoc.pipeline import RAGPipeline


def test_new_hybrid_collection_is_ready_before_first_question(monkeypatch):
    store = Mock(collection="empty")
    store.count.return_value = 0
    store.search.return_value = []
    store.iter_chunks.return_value = iter(())
    pipeline = RAGPipeline(Mock(), store, Mock(), Mock(), retrieval_mode="hybrid")
    monkeypatch.setattr(RAGPipeline, "from_settings", lambda settings: pipeline)

    with TestClient(create_app()) as api:
        store.ensure_collection.assert_called_once_with()
        stats = api.get("/api/stats").json()
        assert stats["points_count"] == 0
        assert (stats["retrieval_mode"], stats["top_k"], stats["reranker_enabled"]) == (
            "hybrid", 4, False,
        )
        reply = api.post("/api/ask", json={"question": "Where is the manual?"})
        assert reply.status_code == 200 and reply.json()["sources"] == []
        assert "empty" in reply.json()["answer"]
        pipeline.llm.generate.assert_not_called()
