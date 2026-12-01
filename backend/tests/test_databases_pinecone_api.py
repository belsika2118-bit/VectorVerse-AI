import numpy as np
import pytest
from fake_pinecone import FakePinecone
from fastapi.testclient import TestClient

from app.main import app
from app.vectorstores.pinecone_store import PineconeProvider

client = TestClient(app)
BASE = "/api/databases/pinecone/indexes"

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
def fakes(monkeypatch):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.databases.log_experiment", lambda *a, **k: None)


@pytest.fixture
def with_fake_pinecone(isolated_providers, tmp_path):
    isolated_providers["pinecone"] = PineconeProvider(tmp_path / "pc-meta", client=FakePinecone())


def test_pinecone_without_a_key_is_listed_but_not_usable():
    by_id = {p["provider"]: p for p in client.get("/api/databases").json()}
    pc = by_id["pinecone"]
    assert pc["integrated"] is True and pc["optional"] is True
    assert pc["status"] in ("not_configured", "not_installed")
    assert pc["capabilities"]["mode"] == "cloud"
    assert client.post(BASE, json={"name": "x1", "metric": "cosine", "index_type": "managed"}
                       ).status_code in (503,)


def test_lifecycle_with_fake_pinecone(with_fake_pinecone):
    r = client.post(BASE, json={"name": "animals", "metric": "cosine", "index_type": "managed"})
    assert r.status_code == 201 and r.json()["index_type"] == "managed"

    r = client.post(f"{BASE}/animals/records", json={"records": [
        {"text": "cat", "metadata": {"tag": "pet"}},
        {"text": "kitten", "metadata": {"tag": "pet"}},
        {"text": "stock", "metadata": {"tag": "finance"}},
    ]})
    assert r.status_code == 200 and r.json()["count"] == 3

    hits = client.post(f"{BASE}/animals/search", json={"query": "cat", "k": 3}).json()["hits"]
    assert hits[0]["text"] == "cat"

    hits = client.post(f"{BASE}/animals/search",
                       json={"query": "cat", "k": 3, "where": {"tag": "finance"}}).json()["hits"]
    assert [h["text"] for h in hits] == ["stock"]

    assert client.post(f"{BASE}/animals/rebuild", json={}).status_code == 400
    assert client.delete(f"{BASE}/animals").status_code == 204
    assert client.get(f"{BASE}/animals").status_code == 404


def test_hnsw_is_refused(with_fake_pinecone):
    r = client.post(BASE, json={"name": "x1", "metric": "cosine", "index_type": "hnsw"})
    assert r.status_code == 400