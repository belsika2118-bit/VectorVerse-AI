import os
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("faiss")

from app.main import app  # noqa: E402
from app.vectorstores import faiss_experiment as fx  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_logging(monkeypatch):
    monkeypatch.setattr("app.api.routes.indexing.log_experiment", lambda *a, **k: None)


def small(**overrides):
    body = {
        "n_vectors": 800, "dimension": 16, "n_queries": 20, "n_clusters": 8, "k": 5,
        "metric": "euclidean", "repeats": 1, "hnsw_ef_search": [8, 64],
        "ivf_nlist": 16, "ivf_nprobe": [1, 16],
    }
    body.update(overrides)
    return body


def test_experiment_measures_every_index():
    r = client.post("/api/indexing/faiss/experiment", json=small())
    assert r.status_code == 200
    body = r.json()
    by_id = {e["id"]: e for e in body["results"]}

    assert set(by_id) == {"flat", "hnsw-ef8", "hnsw-ef64", "ivf-np1", "ivf-np16"}
    assert by_id["flat"]["recall_at_k"] == 1.0
    for entry in body["results"]:
        assert 0.0 <= entry["recall_at_k"] <= 1.0
        assert entry["avg_latency_ms"] > 0
        assert entry["serialized_mb"] > 0
    # Scanning every IVF cluster is exact search again.
    assert by_id["ivf-np16"]["recall_at_k"] >= 0.99
    assert body["hardware"]["faiss"]
    assert body["insights"]


def test_experiment_can_skip_index_families():
    body = client.post(
        "/api/indexing/faiss/experiment",
        json=small(include_hnsw=False, include_ivf=False),
    ).json()
    assert [e["id"] for e in body["results"]] == ["flat"]


def test_ivf_settings_are_validated():
    assert client.post(
        "/api/indexing/faiss/experiment", json=small(n_vectors=100, ivf_nlist=200)
    ).status_code == 422
    assert client.post(
        "/api/indexing/faiss/experiment", json=small(ivf_nprobe=[99])
    ).status_code == 422


def test_only_one_experiment_runs_at_a_time():
    assert fx._RUN_LOCK.acquire(blocking=False)
    try:
        r = client.post("/api/indexing/faiss/experiment", json=small())
        assert r.status_code == 409
    finally:
        fx._RUN_LOCK.release()