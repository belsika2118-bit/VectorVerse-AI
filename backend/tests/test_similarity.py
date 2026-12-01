import os
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import similarity_service as ss

client = TestClient(app)

FAKE_VECTORS = {
    "query": [1.0, 0.0, 0.0],
    "near": [2.0, 0.0, 0.0],
    "big": [10.0, 10.0, 0.0],
    "far": [0.0, 3.0, 0.0],
}


class FakeModel:
    max_seq_length = 128

    def encode(self, texts, **kwargs):
        return np.array([FAKE_VECTORS[t] for t in texts])

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[0, 1, 2] for _ in texts]}


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.similarity.log_experiment", lambda *a, **k: None)


# ---------- pure math ----------

def test_known_values_for_1_2_and_2_4():
    scores = ss.score_all(np.array([1.0, 2.0]), np.array([[2.0, 4.0]]))
    assert scores["cosine"][0] == pytest.approx(1.0)
    assert scores["euclidean"][0] == pytest.approx(5 ** 0.5)
    assert scores["dot"][0] == pytest.approx(10.0)
    assert scores["manhattan"][0] == pytest.approx(3.0)


def test_matches_numpy_on_random_vectors():
    rng = np.random.default_rng(0)
    q = rng.normal(size=16)
    m = rng.normal(size=(5, 16))
    scores = ss.score_all(q, m)
    for i in range(5):
        expected_cos = np.dot(q, m[i]) / (np.linalg.norm(q) * np.linalg.norm(m[i]))
        assert scores["cosine"][i] == pytest.approx(expected_cos)
        assert scores["euclidean"][i] == pytest.approx(np.linalg.norm(q - m[i]))
        assert scores["dot"][i] == pytest.approx(np.dot(q, m[i]))
        assert scores["manhattan"][i] == pytest.approx(np.abs(q - m[i]).sum())


def test_unit_vectors_dot_equals_cosine_and_euclid_squared_relation():
    rng = np.random.default_rng(1)
    q = ss.l2_normalize(rng.normal(size=8))
    m = ss.l2_normalize(rng.normal(size=(4, 8)))
    scores = ss.score_all(q, m)
    for cos, dot_value, dist in zip(scores["cosine"], scores["dot"], scores["euclidean"]):
        assert dot_value == pytest.approx(cos)
        assert dist ** 2 == pytest.approx(2 - 2 * cos)


def test_cosine_is_undefined_for_zero_vector():
    scores = ss.score_all(np.array([0.0, 0.0]), np.array([[1.0, 2.0]]))
    assert scores["cosine"][0] is None
    assert scores["dot"][0] == 0.0


def test_dimension_mismatch_raises():
    with pytest.raises(ss.SimilarityError):
        ss.score_all(np.array([1.0, 2.0]), np.array([[1.0, 2.0, 3.0]]))


def test_ranking_direction_differs_for_similarity_and_distance():
    # Same values: for cosine the biggest is best, for euclidean the smallest is best.
    values = [0.2, 0.9, 0.5]
    assert ss.rank_positions("cosine", values) == [3, 1, 2]
    assert ss.rank_positions("euclidean", values) == [1, 3, 2]


def test_explain_pair_has_steps_for_every_metric():
    steps = ss.explain_pair([1.0, 2.0], [2.0, 4.0])
    assert set(steps) == {"cosine", "euclidean", "dot", "manhattan"}
    assert all(len(v) >= 2 for v in steps.values())


# ---------- API ----------

def test_metrics_endpoint_describes_all_four():
    body = client.get("/api/similarity/metrics").json()
    by_id = {m["id"]: m for m in body["metrics"]}
    assert set(by_id) == {"cosine", "euclidean", "dot", "manhattan"}
    assert by_id["cosine"]["higher_is_better"] is True
    assert by_id["euclidean"]["higher_is_better"] is False
    assert by_id["euclidean"]["kind"] == "distance"


def _search(metric, **extra):
    payload = {"query": "query", "candidates": ["near", "big", "far"], "metric": metric, **extra}
    r = client.post("/api/similarity/search", json=payload)
    assert r.status_code == 200
    return r.json()


def _order(body):
    return [r["text"] for r in body["results"]]


def test_each_metric_gives_its_own_ranking():
    assert _order(_search("cosine")) == ["near", "big", "far"]
    assert _order(_search("dot")) == ["big", "near", "far"]
    assert _order(_search("euclidean")) == ["near", "far", "big"]
    assert _order(_search("manhattan")) == ["near", "far", "big"]


def test_response_contains_every_metric_and_rank():
    body = _search("cosine")
    assert body["dimension"] == 3
    first = body["results"][0]
    assert set(first["scores"]) == {"cosine", "euclidean", "dot", "manhattan"}
    assert first["ranks"]["dot"] == 2  # "near" is second under dot product
    assert body["higher_is_better"] is True


def test_notes_report_disagreement_and_lengths():
    notes = " ".join(_search("cosine")["notes"])
    assert "Vector lengths range" in notes
    assert "rank the candidates differently" in notes


def test_normalize_option_makes_dot_equal_cosine():
    body = _search("dot", normalize=True)
    for item in body["results"]:
        assert item["scores"]["dot"] == pytest.approx(item["scores"]["cosine"], abs=1e-5)
    assert "length 1.0" in " ".join(body["notes"])


def test_numeric_endpoint():
    r = client.post("/api/similarity/vectors", json={"a": [1, 2], "b": [2, 4]})
    assert r.status_code == 200
    body = r.json()
    assert body["scores"]["cosine"] == pytest.approx(1.0)
    assert body["scores"]["dot"] == pytest.approx(10.0)
    assert body["scores"]["manhattan"] == pytest.approx(3.0)
    assert any("same direction" in n for n in body["notes"])


def test_numeric_zero_vector_gives_null_cosine():
    r = client.post("/api/similarity/vectors", json={"a": [0, 0], "b": [1, 2]})
    assert r.status_code == 200
    assert r.json()["scores"]["cosine"] is None


def test_validation_errors():
    assert client.post("/api/similarity/vectors", json={"a": [1, 2], "b": [1]}).status_code == 422
    assert client.post(
        "/api/similarity/search", json={"query": "query", "candidates": []}
    ).status_code == 422
    assert client.post(
        "/api/similarity/search",
        json={"query": "query", "candidates": ["near"], "metric": "hamming"},
    ).status_code == 422
    assert client.post(
        "/api/similarity/search",
        json={"query": "query", "candidates": ["near"], "model_id": "evil/model"},
    ).status_code == 400