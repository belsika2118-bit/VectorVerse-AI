import pytest

from test_documents_api import FakeModel, client, make_index, upload


@pytest.fixture(autouse=True)
def isolated(monkeypatch, sqlite_db):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.documents.log_experiment", lambda *a, **k: None)
    monkeypatch.setattr("app.api.routes.databases.log_experiment", lambda *a, **k: None)


def test_search_highlights_and_chunk_context():
    make_index()
    doc = upload()
    body = {"provider": "faiss", "index_name": "docs"}
    client.post(f"/api/documents/{doc['id']}/index", json=body)

    hits = client.post("/api/documents/search", json={
        **body, "query": "carnivorous cats kept", "k": 1}).json()["hits"]
    hit = hits[0]
    words = {hit["text"][s:e].lower() for s, e in hit["highlights"]}
    assert {"cats", "carnivorous", "kept"} <= words

    ctx = client.get(f"/api/documents/chunks/{hit['chunk_id']}/context?before=1&after=1").json()
    assert ctx["focus_chunk_id"] == hit["chunk_id"]
    assert [c["chunk_index"] for c in ctx["items"]] == [0, 1]
    assert client.get("/api/documents/chunks/99999/context").status_code == 404