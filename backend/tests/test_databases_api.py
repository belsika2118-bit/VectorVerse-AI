from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_providers_are_honest_about_integration():
    body = client.get("/api/databases").json()
    by_id = {p["provider"]: p for p in body}
    assert all(p["integrated"] is True for p in body)
    assert by_id["faiss"]["capabilities"]["metadata_filtering"] is False
    assert by_id["pinecone"]["optional"] is True