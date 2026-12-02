import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.experiment_service import log_experiment
from app.database.session import get_db

client = TestClient(app)


@pytest.fixture
def seeded(sqlite_db):
    # If this fixture fails, send me the full error: it means sqlite_db is shaped differently.
    provider = app.dependency_overrides.get(get_db, get_db)
    gen = provider()
    db = next(gen)
    log_experiment(db, module="evaluation", name="run A", parameters={"k": 5, "alpha": 0.5},
                   result={"vector": {"hit_rate": 0.6}}, duration_ms=10.0)
    log_experiment(db, module="evaluation", name="run B", parameters={"k": 5, "alpha": 0.7},
                   result={"vector": {"hit_rate": 0.8}}, duration_ms=12.0)
    log_experiment(db, module="benchmark", name="bench", parameters={"k": 10},
                   result={"p50_ms": 1.5}, duration_ms=50.0)
    db.commit()
    return db


def test_modules_and_filtered_listing(seeded):
    mods = client.get("/api/history/modules").json()
    assert {m["module"]: m["count"] for m in mods["modules"]} == {"evaluation": 2, "benchmark": 1}
    body = client.get("/api/history/runs", params={"module": "evaluation"}).json()
    assert body["total"] == 2 and [r["name"] for r in body["items"]] == ["run B", "run A"]  # newest first


def test_compare_and_delete(seeded):
    items = client.get("/api/history/runs", params={"module": "evaluation"}).json()["items"]
    a, b = items[1]["id"], items[0]["id"]
    body = client.get("/api/history/compare", params={"a": a, "b": b}).json()
    assert body["same_module"] is True
    assert [d["key"] for d in body["parameter_diff"]] == ["alpha"]
    assert [d["key"] for d in body["result_diff"]] == ["vector.hit_rate"]
    assert client.delete(f"/api/history/runs/{a}").status_code == 200
    assert client.delete(f"/api/history/runs/{a}").status_code == 404
    assert client.get("/api/history/compare", params={"a": a, "b": b}).status_code == 404


def test_validation():
    assert client.get("/api/history/runs", params={"limit": 0}).status_code == 422
    assert client.post("/api/history/delete-older", params={"days": 0}).status_code == 422