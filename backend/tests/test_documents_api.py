import re
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.document import Chunk, ChunkEmbedding

client = TestClient(app)
DB = "/api/databases/faiss/indexes"

# Paragraphs: 54 + 41 characters pack into one chunk, 59 + 56 into the second (size 120).
DOC = (
    "Cats are small carnivorous mammals often kept as pets.\n\n"
    "Kittens sleep a lot and play with string.\n\n"
    "The stock market fell sharply today as interest rates rose.\n\n"
    "Investors worry about inflation and central bank policy."
)


class FakeModel:
    """Bag-of-words vectors: texts that share words are close. No model download."""

    max_seq_length = 128

    def encode(self, texts, **kwargs):
        out = np.full((len(texts), 64), 0.01)
        for row, text in zip(out, texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                row[zlib.crc32(word.encode()) % 64] += 1.0
        return out

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[0, 1, 2] for _ in texts]}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, sqlite_db):
    monkeypatch.setattr("app.services.embedding_service.get_model", lambda model_id: FakeModel())
    monkeypatch.setattr("app.api.routes.documents.log_experiment", lambda *a, **k: None)
    monkeypatch.setattr("app.api.routes.databases.log_experiment", lambda *a, **k: None)


def upload(name="pets.txt", content=DOC, expect=201, **form):
    data = {"chunk_strategy": "paragraph", "chunk_size": "120", "chunk_overlap": "20", **form}
    r = client.post("/api/documents", files={"file": (name, content.encode(), "text/plain")}, data=data)
    assert r.status_code == expect, r.text
    return r.json()


def make_index(name="docs"):
    r = client.post(DB, json={"name": name, "metric": "cosine", "index_type": "flat"})
    assert r.status_code == 201, r.text


def test_upload_chunks_and_list():
    doc = upload(title="Pets and money")
    assert doc["title"] == "Pets and money" and doc["chunk_count"] == 2
    assert doc["indexed_in"] == []
    chunks = client.get(f"/api/documents/{doc['id']}/chunks").json()
    assert chunks["total"] == 2
    assert all(c["text"] in DOC for c in chunks["items"])
    assert chunks["items"][0]["char_start"] == 0
    assert [d["id"] for d in client.get("/api/documents").json()] == [doc["id"]]
    assert client.get("/api/documents/999/chunks").status_code == 404


def test_duplicates_and_bad_files_are_refused():
    first = upload()
    r = client.post("/api/documents", files={"file": ("again.txt", DOC.encode(), "text/plain")})
    assert r.status_code == 409 and str(first["id"]) in r.json()["detail"]
    upload(name="x.exe", content="hello", expect=400)
    upload(name="empty.txt", content="   ", expect=400)
    upload(name="big.txt", content="a " * 1_100_000, expect=413)
    upload(name="o.txt", content="Hello there. " * 40, chunk_overlap="500", expect=422)


def test_chunk_preview_needs_no_database():
    r = client.post("/api/documents/chunk-preview", json={
        "text": DOC, "chunk_strategy": "fixed", "chunk_size": 100, "chunk_overlap": 20})
    body = r.json()
    assert r.status_code == 200 and body["total_chunks"] == body["shown"] >= 3


def test_index_search_and_delete_lifecycle():
    make_index()
    doc = upload(title="pets")
    r = client.post(f"/api/documents/{doc['id']}/index", json={"provider": "faiss", "index_name": "docs"})
    assert r.json()["indexed"] == 2 and r.json()["skipped"] == 0

    again = client.post(f"/api/documents/{doc['id']}/index", json={"provider": "faiss", "index_name": "docs"})
    assert again.json()["indexed"] == 0 and again.json()["skipped"] == 2  # idempotent

    listed = client.get("/api/documents").json()[0]
    assert listed["indexed_in"] == [{"provider": "faiss", "index_name": "docs", "chunks": 2}]

    r = client.post("/api/documents/search", json={
        "provider": "faiss", "index_name": "docs",
        "query": "Cats are small carnivorous mammals often kept as pets", "k": 2})
    hits = r.json()["hits"]
    assert hits[0]["text"].startswith("Cats are small") and hits[0]["orphan"] is False
    assert hits[0]["document_title"] == "pets" and hits[0]["chunk_index"] == 0
    assert [
        hits[0]["text"][start:end].lower() for start, end in hits[0]["highlights"]
    ] == ["cats", "small", "carnivorous", "mammals", "often", "kept", "pets"]

    r = client.delete(f"/api/documents/{doc['id']}")
    assert r.json() == {"deleted_chunks": 2, "vectors_removed": 2, "cleanup_failures": []}
    assert client.get(f"{DB}/docs").json()["count"] == 0
    assert client.get("/api/documents").json() == []


def test_orphans_are_flagged_not_hidden(sqlite_db):
    make_index()
    doc = upload()
    client.post(f"/api/documents/{doc['id']}/index", json={"provider": "faiss", "index_name": "docs"})
    with sqlite_db() as session:  # simulate PostgreSQL losing the rows
        session.query(ChunkEmbedding).delete()
        session.query(Chunk).delete()
        session.commit()
    hits = client.post("/api/documents/search", json={
        "provider": "faiss", "index_name": "docs", "query": "cats pets"}).json()["hits"]
    assert hits and all(h["orphan"] for h in hits)
    assert hits[0]["text"] and hits[0]["document_title"] is None


def test_unindex_and_index_deletion_keep_links_in_sync():
    make_index()
    doc = upload()
    body = {"provider": "faiss", "index_name": "docs"}
    client.post(f"/api/documents/{doc['id']}/index", json=body)
    assert client.post(f"/api/documents/{doc['id']}/unindex", json=body).json() == {"removed": 2}
    assert client.get("/api/documents").json()[0]["indexed_in"] == []
    assert client.get(f"{DB}/docs").json()["count"] == 0

    client.post(f"/api/documents/{doc['id']}/index", json=body)
    assert client.delete(f"{DB}/docs").status_code == 204  # deleting the index forgets the links
    assert client.get("/api/documents").json()[0]["indexed_in"] == []

    make_index()  # same name, new empty index
    again = client.post(f"/api/documents/{doc['id']}/index", json=body).json()
    assert again["indexed"] == 2


def test_indexing_into_a_missing_index_is_a_404():
    doc = upload()
    r = client.post(f"/api/documents/{doc['id']}/index", json={"provider": "faiss", "index_name": "nope"})
    assert r.status_code == 404


def test_rag_retrieve_only_then_answer_with_a_fake_llm(monkeypatch):
    from app.services import llm_service

    monkeypatch.setattr("app.api.routes.rag.log_experiment", lambda *a, **k: None)
    make_index()
    doc = upload(title="pets")
    target = {"provider": "faiss", "index_name": "docs"}
    client.post(f"/api/documents/{doc['id']}/index", json=target)
    ask = {**target, "question": "What are cats?", "k": 2}

    monkeypatch.setattr(llm_service, "is_configured", lambda: False)
    r = client.post("/api/rag/answer", json=ask).json()
    assert r["mode"] == "retrieve_only" and r["answer"] is None
    assert r["sources"][0]["n"] == 1 and r["sources"][0]["document_title"] == "pets"
    assert '<source id="1"' in r["user_prompt"]
    assert client.get("/api/rag/status").json()["configured"] is False

    monkeypatch.setattr(llm_service, "is_configured", lambda: True)
    monkeypatch.setattr(
        llm_service, "generate",
        lambda system, user: llm_service.LLMAnswer(
            "Cats are pets [1] [7].", "fake-model", 10, 5, 1.0
        ),
    )
    r = client.post("/api/rag/answer", json=ask).json()
    assert r["mode"] == "answer" and r["cited"] == [1] and r["model"] == "fake-model"

    r = client.post("/api/rag/answer", json={**ask, "use_llm": False}).json()
    assert r["mode"] == "retrieve_only" and r["answer"] is None


def test_rag_errors_are_clean():
    r = client.post("/api/rag/answer", json={
        "provider": "faiss", "index_name": "nope", "question": "anything here"})
    assert r.status_code == 404
    r = client.post("/api/rag/answer", json={
        "provider": "faiss", "index_name": "docs", "question": "x"})
    assert r.status_code == 422