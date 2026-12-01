import os
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_experiment_logging(monkeypatch):
    """Keep tests from writing rows into the development database."""
    monkeypatch.setattr("app.api.routes.vectors.log_experiment", lambda *a, **k: None)


def test_magnitude_endpoint():
    r = client.post("/api/vectors/magnitude", json={"vector": [3, 4]})
    assert r.status_code == 200
    body = r.json()
    assert body["result"] == pytest.approx(5.0)
    assert body["dimensions"] == 2
    assert body["steps"]


def test_add_endpoint_returns_vector():
    r = client.post("/api/vectors/add", json={"a": [3, 4], "b": [1, 2]})
    assert r.status_code == 200
    assert r.json()["result"] == [4.0, 6.0]


def test_dot_endpoint():
    r = client.post("/api/vectors/dot", json={"a": [3, 4], "b": [1, 2]})
    assert r.json()["result"] == pytest.approx(11.0)


def test_mismatched_dimensions_rejected():
    r = client.post("/api/vectors/add", json={"a": [1, 2], "b": [1, 2, 3]})
    assert r.status_code == 422


def test_zero_vector_normalize_rejected():
    r = client.post("/api/vectors/normalize", json={"vector": [0, 0]})
    assert r.status_code == 400
    assert "zero vector" in r.json()["detail"].lower()


def test_empty_vector_rejected():
    assert client.post("/api/vectors/info", json={"vector": []}).status_code == 422


def test_non_numeric_rejected():
    r = client.post("/api/vectors/info", json={"vector": ["a", 2]})
    assert r.status_code == 422


def test_too_many_dimensions_rejected():
    r = client.post("/api/vectors/info", json={"vector": [1.0] * 101})
    assert r.status_code == 422