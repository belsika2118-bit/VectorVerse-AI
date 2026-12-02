import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
RUN = {"id": 7, "module": "benchmark", "name": "bench", "duration_ms": 5.0, "created_at": None,
       "parameters": {"k": 10}, "result": {"p50_ms": 1.5}, "metrics": {"p50_ms": 1.5}}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, sqlite_db):
    monkeypatch.setattr("app.api.routes.report.reader.get_run", lambda db, rid: RUN if rid == 7 else None)


def test_preview_reports_missing_runs():
    r = client.post("/api/report/preview", json={"run_ids": [7, 99]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["included"] == 1 and body["missing_ids"] == [99]
    assert "### Run #7" in body["markdown"] and "synthetic" in body["markdown"].lower()


def test_nothing_found_and_validation():
    assert client.post("/api/report/preview", json={"run_ids": [99]}).status_code == 404
    for bad in ({"run_ids": []}, {"run_ids": [1, 1]}, {"run_ids": [0]}, {"run_ids": list(range(1, 22))},
                {"run_ids": [7], "title": ""}):
        assert client.post("/api/report/preview", json=bad).status_code == 422