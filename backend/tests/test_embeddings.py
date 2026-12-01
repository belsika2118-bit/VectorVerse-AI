import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import embedding_service as es

client = TestClient(app)

FAKE_VECTORS = {
    "same one": [1.0, 0.0, 0.0],
    "same two": [2.0, 0.0, 0.0],  # same direction, different length
    "different": [0.0, 1.0, 0.0],  # perpendicular
}


class FakeModel:
    max_seq_length = 5

    def encode(self, texts, **kwargs):
        return np.array([FAKE_VECTORS.get(t, [1.0, 1.0, 1.0]) for t in texts])

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.embeddings.log_experiment", lambda *a, **k: None)


def test_cosine_matrix_ignores_length():
    m = es.cosine_matrix(np.array(list(FAKE_VECTORS.values())))
    assert m[0, 1] == pytest.approx(1.0)  # same direction
    assert m[0, 2] == pytest.approx(0.0)  # perpendicular
    assert np.allclose(np.diag(m), 1.0)


def test_unknown_model_is_rejected():
    with pytest.raises(es.UnknownModelError):
        es.resolve_model_id("someone/evil-model")


def test_generate_reads_dimension_from_output():
    r = client.post("/api/embeddings/generate", json={"texts": ["same one", "different"]})
    assert r.status_code == 200
    body = r.json()
    assert body["dimension"] == 3  # the fake model outputs 3 numbers
    assert len(body["items"]) == 2
    assert body["items"][0]["values"] == [1.0, 0.0, 0.0]
    assert body["items"][0]["norm"] == pytest.approx(1.0)


def test_generate_flags_truncation():
    long_text = "one two three four five six"  # 6 words + 2 special = 8 tokens > 5
    r = client.post("/api/embeddings/generate", json={"texts": [long_text, "same one"]})
    items = r.json()["items"]
    assert items[0]["truncated"] is True
    assert items[1]["truncated"] is False


def test_compare_ranks_most_similar_first():
    r = client.post(
        "/api/embeddings/compare",
        json={"texts": ["same one", "same two", "different"]},
    )
    assert r.status_code == 200
    body = r.json()
    top = body["pairs"][0]
    assert (top["a_index"], top["b_index"]) == (0, 1)
    assert top["cosine"] == pytest.approx(1.0)
    assert len(body["pairs"]) == 3
    assert body["matrix"][0][2] == pytest.approx(0.0)


def test_unknown_model_returns_400():
    r = client.post("/api/embeddings/generate", json={"texts": ["a"], "model_id": "x/y"})
    assert r.status_code == 400


def test_validation_errors():
    assert client.post("/api/embeddings/generate", json={"texts": []}).status_code == 422
    assert client.post("/api/embeddings/generate", json={"texts": ["   "]}).status_code == 422
    assert client.post("/api/embeddings/generate", json={"texts": ["a"] * 11}).status_code == 422
    assert client.post("/api/embeddings/compare", json={"texts": ["only one"]}).status_code == 422


def test_model_list_contains_default():
    r = client.get("/api/embeddings/models")
    assert r.status_code == 200
    body = r.json()
    ids = [m["model_id"] for m in body["models"]]
    assert body["default_model_id"] in ids


@pytest.mark.skipif(
    os.getenv("RUN_MODEL_TESTS") != "1",
    reason="Downloads a real model. Run with: $env:RUN_MODEL_TESTS='1'; pytest",
)
def test_real_model_similar_sentences_score_higher(monkeypatch):
    monkeypatch.undo()  # remove the fake model
    batch = es.embed_texts(
        ["The cat sits on the mat", "A kitten is resting on the rug", "Stock markets fell sharply"]
    )
    m = es.cosine_matrix(batch.vectors)
    assert batch.dimension == batch.vectors.shape[1]
    assert m[0, 1] > m[0, 2]