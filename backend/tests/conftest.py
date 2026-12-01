import sys
from pathlib import Path

import pytest

backend_root = str(Path(__file__).resolve().parents[1])
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from app.vectorstores import registry
from app.vectorstores.chroma_store import ChromaProvider
from app.vectorstores.faiss_store import FaissProvider
from app.vectorstores.pinecone_store import PineconeProvider
from app.vectorstores.qdrant_store import QdrantProvider


@pytest.fixture(autouse=True)
def isolated_providers(monkeypatch, tmp_path):
    providers = {
        "faiss": FaissProvider(tmp_path / "faiss"),
        "chroma": ChromaProvider(tmp_path / "chroma"),
        "qdrant": QdrantProvider(
            meta_dir=tmp_path / "qdrant-meta", path=tmp_path / "qdrant"
        ),
        "pinecone": PineconeProvider(
            meta_dir=tmp_path / "pinecone-meta", api_key=""
        ),
    }
    monkeypatch.setattr(registry, "_providers", providers)
    yield providers
    providers["qdrant"].close()