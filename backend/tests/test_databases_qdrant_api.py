import numpy as np
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("qdrant_client")

from app.main import app  # noqa: E402

client = TestClient(app)
BASE = "/api/databases/qdrant/indexes"

VECS = {
    "dimension probe": [1.0, 1.0, 1.0],
    "cat": [1.0, 0.0, 0.0],
    "kitten": [0.9, 0.1, 0.0],
    "stock": [0.0, 0.0, 1.0],
}


class FakeModel:
    max_seq_length = 128

    def encode(self, texts, **kwargs):
        return np.array([VECS[t] for t in texts])

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[0, 1, 2] for _ in texts]}


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.databases.log_experiment", lambda *a, **k: None)


def test_qdrant_is_integrated_in_local_mode():
    by_id = {p["provider"]: p for p in client.get("/api/databases").json()}
    q = by_id["qdrant"]
    assert q["integrated"] is True and q["status"] == "available"
    assert q["capabilities"]["mode"] == "local"
    assert q["capabilities"]["metadata_filtering"] is True


def test_lifecycle_with_filter():
    r = client.post(BASE, json={"name": "animals", "metric": "cosine", "index_type": "flat"})
    assert r.status_code == 201 and r.json()["dimension"] == 3

    r = client.post(f"{BASE}/animals/records", json={"records": [
        {"text": "cat", "metadata": {"tag": "pet"}},
        {"text": "kitten", "metadata": {"tag": "pet"}},
        {"text": "stock", "metadata": {"tag": "finance"}},
    ]})
    assert r.status_code == 200 and r.json()["count"] == 3

    hits = client.post(f"{BASE}/animals/search", json={"query": "cat", "k": 3}).json()["hits"]
    assert hits[0]["text"] == "cat" and hits[0]["score"] == pytest.approx(1.0, abs=1e-3)

    hits = client.post(f"{BASE}/animals/search",
                       json={"query": "cat", "k": 3, "where": {"tag": "finance"}}).json()["hits"]
    assert [h["text"] for h in hits] == ["stock"]

    r = client.post(f"{BASE}/animals/records/delete", json={"ids": [hits[0]["record_id"]]})
    assert r.json()["deleted"] == 1 and r.json()["count"] == 2

    assert client.post(f"{BASE}/animals/rebuild", json={"index_type": "flat"}).status_code == 400
    assert client.delete(f"{BASE}/animals").status_code == 204
    assert client.get(f"{BASE}/animals").status_code == 404


def test_hnsw_is_refused_in_local_mode():
    r = client.post(BASE, json={"name": "x", "metric": "cosine", "index_type": "hnsw"})
    assert r.status_code == 400 and "FLAT" in r.json()["detail"]