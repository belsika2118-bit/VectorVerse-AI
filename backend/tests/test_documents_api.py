def test_targets_list_only_indexes_that_hold_chunks():
    assert client.get("/api/documents/targets").json() == []
    make_index()
    doc = upload()
    client.post(f"/api/documents/{doc['id']}/index", json={"provider": "faiss", "index_name": "docs"})
    targets = client.get("/api/documents/targets").json()
    assert len(targets) == 1
    t = targets[0]
    assert (t["provider"], t["index_name"], t["chunks"], t["documents"]) == ("faiss", "docs", 2, 1)
    assert t["model_id"]
    client.delete(f"/api/documents/{doc['id']}")
    assert client.get("/api/documents/targets").json() == []


def test_chunk_context_returns_neighbours():
    doc = upload()
    items = client.get(f"/api/documents/{doc['id']}/chunks").json()["items"]
    first, second = items[0]["id"], items[1]["id"]

    body = client.get(f"/api/documents/chunks/{first}/context", params={"before": 1, "after": 1}).json()
    assert body["document_title"] == "pets" and body["total_chunks"] == 2
    assert [c["chunk_index"] for c in body["chunks"]] == [0, 1]
    assert [c["is_target"] for c in body["chunks"]] == [True, False]

    alone = client.get(f"/api/documents/chunks/{second}/context", params={"before": 0, "after": 0}).json()
    assert [c["id"] for c in alone["chunks"]] == [second]

    assert client.get("/api/documents/chunks/99999/context").status_code == 404
    assert client.get(f"/api/documents/chunks/{first}/context", params={"before": 9}).status_code == 422


def test_search_can_be_limited_to_one_document():
    pytest.importorskip("qdrant_client")  # Qdrant local mode supports metadata filters
    r = client.post("/api/databases/qdrant/indexes",
                    json={"name": "docs", "metric": "cosine", "index_type": "flat"})
    assert r.status_code == 201
    a = upload()
    b = upload(name="space.txt",
               content="Rockets burn fuel to reach orbit.\n\nSatellites circle the Earth.")
    for doc in (a, b):
        client.post(f"/api/documents/{doc['id']}/index", json={"provider": "qdrant", "index_name": "docs"})

    everything = client.post("/api/documents/search", json={
        "provider": "qdrant", "index_name": "docs", "query": "satellites in orbit", "k": 5}).json()["hits"]
    assert {h["document_id"] for h in everything} == {a["id"], b["id"]}

    only_a = client.post("/api/documents/search", json={
        "provider": "qdrant", "index_name": "docs", "query": "satellites in orbit", "k": 5,
        "where": {"doc_id": a["id"]}}).json()["hits"]
    assert only_a and all(h["document_id"] == a["id"] for h in only_a)

    # FAISS cannot filter: a clear 400, not a wrong answer.
    make_index()
    client.post(f"/api/documents/{a['id']}/index", json={"provider": "faiss", "index_name": "docs"})
    r = client.post("/api/documents/search", json={
        "provider": "faiss", "index_name": "docs", "query": "cats", "where": {"doc_id": a["id"]}})
    assert r.status_code == 400