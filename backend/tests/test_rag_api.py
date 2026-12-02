import pytest
from fake_models import BagOfWordsModel
from fastapi.testclient import TestClient

from app.main import app
from app.services.llm_service import LlmError, LlmResult

client = TestClient(app)
ASK = "/api/rag/ask"
TEXT = ("Cats are small carnivorous mammals often kept as pets.\n\n"
        "Kittens sleep a lot and play with string.\n\n"
        "The stock market fell sharply today as interest rates rose.")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, sqlite_db):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda m: BagOfWordsModel())
    for module in ("advanced_search", "documents", "databases", "rag"):
        monkeypatch.setattr(f"app.api.routes.{module}.log_experiment", lambda *a, **k: None)
    monkeypatch.setattr("app.api.routes.rag.is_configured", lambda: True)


@pytest.fixture
def indexed():
    r = client.post("/api/databases/faiss/indexes", json={"name": "docs", "metric": "cosine", "index_type": "flat"})
    assert r.status_code == 201, r.text
    r = client.post("/api/documents", files={"file": ("pets.txt", TEXT.encode(), "text/plain")},
                    data={"chunk_strategy": "paragraph", "chunk_size": "120", "chunk_overlap": "20"})
    assert r.status_code == 201, r.text
    r = client.post(f"/api/documents/{r.json()['id']}/index", json={"provider": "faiss", "index_name": "docs"})
    assert r.status_code == 200, r.text


def ask(expect=200, **body):
    payload = {"provider": "faiss", "index_name": "docs", "query": "stock market", "mode": "hybrid", **body}
    r = client.post(ASK, json=payload)
    assert r.status_code == expect, r.text
    return r.json()


def test_answer_is_checked_against_real_sources(monkeypatch, indexed):
    seen = {}

    def fake(system, user, max_tokens=700):
        seen["user"] = user
        return LlmResult("Rates rose [1] and something invented [9].", 12.0, "fake-model")

    monkeypatch.setattr("app.api.routes.rag.generate_answer", fake)
    body = ask()
    assert "<sources>" in seen["user"] and "[1] (document: pets)" in seen["user"]
    assert body["cited"] == [1] and body["invalid_citations"] == [9]
    assert body["sources"][0]["cited"] is True and body["llm_model"] == "fake-model"
    assert any("do not exist" in w for w in body["warnings"])


def test_no_sources_means_no_model_call(monkeypatch, indexed):
    def boom(*a, **k):
        raise AssertionError("the model must not be called without sources")

    monkeypatch.setattr("app.api.routes.rag.generate_answer", boom)
    body = ask(mode="vector", score_threshold=0.999)
    assert body["answer"] is None and body["sources"] == [] and body["no_answer_reason"]


def test_not_configured_is_a_503(monkeypatch):
    monkeypatch.setattr("app.api.routes.rag.is_configured", lambda: False)
    assert ask(expect=503)["detail"]


def test_llm_failure_is_a_502_without_leaking(monkeypatch, indexed):
    def fail(*a, **k):
        raise LlmError("The language model service returned HTTP 401.")

    monkeypatch.setattr("app.api.routes.rag.generate_answer", fail)
    assert "401" in ask(expect=502)["detail"]


def test_context_limit_drops_passages(monkeypatch, indexed):
    monkeypatch.setattr("app.api.routes.rag.generate_answer", lambda s, u, max_tokens=700: LlmResult("ok [1]", 1.0, "m"))
    body = ask(mode="vector", k=3, max_context_chars=1000)
    assert body["used_in_prompt"] <= body["retrieved"]
    