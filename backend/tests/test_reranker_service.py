import pytest

from app.services import reranker_service as rs


def test_only_allowlisted_models_load():
    with pytest.raises(rs.UnknownRerankerError):
        rs.get_reranker("someone/evil-model")


def test_scores_are_returned_as_floats(monkeypatch):
    class Fake:
        def predict(self, pairs, show_progress_bar=False):
            return [len(text) for _query, text in pairs]

    monkeypatch.setattr(rs, "get_reranker", lambda model_id: Fake())
    scores, ms = rs.rerank_scores("q", ["a", "abc"], next(iter(rs.RERANKER_CATALOG)))
    assert scores == [1.0, 3.0] and ms >= 0