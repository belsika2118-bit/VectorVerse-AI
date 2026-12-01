import pytest
from app.vectorstores import registry
from app.vectorstores.chroma_store import ChromaProvider
from app.vectorstores.faiss_store import FaissProvider
from app.vectorstores.qdrant_store import QdrantProvider


@pytest.fixture(autouse=True)
def isolated_providers(monkeypatch, tmp_path):
    """Every test gets fresh, empty providers in a temporary folder (Qdrant in local mode)."""
    providers = {
        "faiss": FaissProvider(tmp_path / "faiss"),
        "chroma": ChromaProvider(tmp_path / "chroma"),
        "qdrant": QdrantProvider(meta_dir=tmp_path / "qdrant-meta", path=tmp_path / "qdrant"),
    }
    monkeypatch.setattr(registry, "_providers", providers)
    yield providers
    providers["qdrant"].close()