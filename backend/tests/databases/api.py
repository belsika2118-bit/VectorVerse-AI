def test_providers_are_honest_about_integration():
    body = client.get("/api/databases").json()
    by_id = {p["provider"]: p for p in body}
    assert by_id["faiss"]["integrated"] is True
    assert by_id["faiss"]["capabilities"]["metadata_filtering"] is False
    assert by_id["pinecone"]["integrated"] is False
    assert by_id["pinecone"]["optional"] is True