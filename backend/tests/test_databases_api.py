import numpy as np
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("faiss")

from app.main import app  # noqa: E402
from app.vectorstores import registry  # noqa: E402
from app.vectorstores.faiss_store import FaissProvider  # noqa: E402

client = TestClient(app)
BASE = "/api/databases/faiss/indexes"

VECS = {
    "dimension probe": [1.0, 1.0, 1.0],
    "cat": [1.0, 0.0, 0.0],
    "kitten": [0.9, 0.1, 0.0],
    "car": [0.0, 1.0, 0.0],
    "stock": [0.0, 0.0, 1.0],
}


class FakeModel:
    max_seq_length = 128

    def encode(self, texts, **kwargs):
        return np.array([VECS[t] for t in texts])

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[0, 1, 2] for _ in texts]}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path, isolated_providers):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.databases.log_experiment", lambda *a, **k: None)
    monkeypatch.setattr(
        registry,
        "_providers",
        {
            "faiss": FaissProvider(tmp_path / "faiss"),
            "qdrant": isolated_providers["qdrant"],
        },
    )


def create(name="animals", **extra):
    return client.post(BASE, json={"name": name, "metric": "cosine", "index_type": "flat", **extra})


def add(name, texts):
    return client.post(
        f"{BASE}/{name}/records",
        json={"records": [{"text": t, "metadata": {"tag": "demo"}} for t in texts]},
    )


def test_providers_are_honest_about_integration():
    body = client.get("/api/databases").json()
    by_id = {p["provider"]: p for p in body}
    assert by_id["faiss"]["integrated"] is True
    assert by_id["faiss"]["capabilities"]["metadata_filtering"] is False
    assert by_id["qdrant"]["integrated"] is True
    assert by_id["qdrant"]["capabilities"]["metadata_filtering"] is True
    assert all(by_id[p]["integrated"] is False for p in ("chroma", "pinecone"))
    assert by_id["pinecone"]["optional"] is True


def test_full_lifecycle():
    r = create()
    assert r.status_code == 201
    assert r.json()["dimension"] == 3  # read from the (fake) model output

    r = add("animals", ["cat", "kitten", "car"])
    assert r.status_code == 200 and r.json()["count"] == 3

    r = client.post(f"{BASE}/animals/search", json={"query": "cat", "k": 2})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert [h["text"] for h in hits] == ["cat", "kitten"]
    assert hits[0]["score"] == pytest.approx(1.0)
    assert hits[0]["metadata"] == {"tag": "demo"}

    records = client.get(f"{BASE}/animals/records").json()
    assert records["total"] == 3 and len(records["items"]) == 3

    r = client.post(f"{BASE}/animals/records/delete", json={"ids": [hits[0]["record_id"], "zzz"]})
    assert r.json() == {"deleted": 1, "missing": ["zzz"], "count": 2}

    assert client.delete(f"{BASE}/animals").status_code == 204
    assert client.get(f"{BASE}/animals").status_code == 404


def test_not_integrated_provider_returns_501():
    assert client.get("/api/databases/chroma/indexes").status_code == 501
    assert client.get("/api/databases/mystery/indexes").status_code == 404


def test_duplicate_index_and_bad_names():
    assert create().status_code == 201
    assert create().status_code == 409
    assert create(name="Bad Name").status_code == 422


def test_unsupported_combination_is_a_400():
    r = client.post(BASE, json={"name": "x", "metric": "manhattan", "index_type": "hnsw"})
    assert r.status_code == 400
    assert "manhattan" in r.json()["detail"]


def test_untrained_ivf_search_is_a_409():
    r = client.post(BASE, json={"name": "ivf1", "metric": "euclidean", "index_type": "ivf",
                                "params": {"nlist": 8}})
    assert r.status_code == 201
    add("ivf1", ["cat", "car", "stock"])
    r = client.post(f"{BASE}/ivf1/search", json={"query": "cat"})
    assert r.status_code == 409
    assert "not trained" in r.json()["detail"]


def test_rebuild_endpoint():
    create()
    add("animals", ["cat", "kitten", "car"])
    r = client.post(f"{BASE}/animals/rebuild", json={"index_type": "hnsw", "params": {"m": 8}})
    assert r.status_code == 200
    assert r.json()["index_type"] == "hnsw"
    assert client.post(f"{BASE}/animals/search", json={"query": "cat", "k": 1}).status_code == 200