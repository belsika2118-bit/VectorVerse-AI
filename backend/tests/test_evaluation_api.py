import pytest
from fake_models import BagOfWordsModel
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
EVAL = "/api/evaluation/retrieval"

PETS = ("Cats are small carnivorous mammals often kept as pets.\n\n"
        "Kittens sleep a lot and play with string.\n\n"
        "The stock market fell sharply today as interest rates rose.\n\n"
        "Investors worry about inflation and central bank policy.")
SPACE = "Rockets burn fuel to reach orbit.\n\nSatellites circle the Earth."

CASES = [
    {"question": "stock market", "expected_title": "pets", "expected_contains": "stock market"},
    {"question": "satellites orbit", "expected_title": "space", "expected_contains": "orbit"},
    {"question": "purple elephant tax calendar"},  # unanswerable
]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, sqlite_db):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda m: BagOfWordsModel())
    for module in ("advanced_search", "documents", "databases", "evaluation"):
        monkeypatch.setattr(f"app.api.routes.{module}.log_experiment", lambda *a, **k: None)


def setup():
    r = client.post("/api/databases/faiss/indexes",
                    json={"name": "docs", "metric": "cosine", "index_type": "flat"})
    assert r.status_code == 201, r.text
    for name, content in (("pets.txt", PETS), ("space.txt", SPACE)):
        r = client.post("/api/documents", files={"file": (name, content.encode(), "text/plain")},
                        data={"chunk_strategy": "paragraph", "chunk_size": "120", "chunk_overlap": "20"})
        assert r.status_code == 201, r.text
        r = client.post(f"/api/documents/{r.json()['id']}/index",
                        json={"provider": "faiss", "index_name": "docs"})
        assert r.status_code == 200, r.text


def evaluate(expect=200, **body):
    payload = {"provider": "faiss", "index_name": "docs", "cases": CASES,
               "modes": ["vector", "keyword", "hybrid"], **body}
    r = client.post(EVAL, json=payload)
    assert r.status_code == expect, r.text
    return r.json()


def by_mode(body):
    return {s["mode"]: s for s in body["summaries"]}


def test_all_modes_find_the_answers_and_abstain_differently():
    setup()
    s = by_mode(evaluate())
    for mode in ("vector", "keyword", "hybrid"):
        assert s[mode]["answerable"] == 2 and s[mode]["hit_rate"] == 1.0
    # vector and hybrid always return candidates without a threshold; keyword finds no match
    assert s["vector"]["abstain_rate"] == 0.0
    assert s["keyword"]["abstain_rate"] == 1.0
    assert s["hybrid"]["abstain_rate"] == 0.0


def test_threshold_makes_vector_abstain_but_keyword_matches_survive_in_hybrid():
    setup()
    body = evaluate(score_threshold=0.99)
    s = by_mode(body)
    assert s["vector"]["hits"] == 0 and s["vector"]["abstain_rate"] == 1.0
    assert s["hybrid"]["hits"] == 2 and s["hybrid"]["abstain_rate"] == 1.0
    assert any("hybrid abstains less" in w for w in body["warnings"])


def test_per_question_rows_and_small_set_warning():
    setup()
    body = evaluate(modes=["keyword"])
    assert [c["answerable"] for c in body["cases"]] == [True, True, False]
    first = body["cases"][0]["results"]["keyword"]
    assert first["first_relevant_rank"] == 1 and first["top_title"] == "pets"
    assert any("wide" in w for w in body["warnings"])


def test_evaluation_does_not_log_every_single_search(monkeypatch):
    setup()
    calls = []
    monkeypatch.setattr("app.api.routes.advanced_search.log_experiment", lambda *a, **k: calls.append(1))
    evaluate()
    assert calls == []


def test_missing_index_and_validation():
    assert evaluate(expect=404, modes=["vector"])["detail"]
    for bad in ({"cases": []}, {"cases": CASES * 20}, {"modes": []},
                {"modes": ["vector", "vector"]}, {"k": 0}, {"modes": ["magic"]}):
        evaluate(expect=422, **bad)