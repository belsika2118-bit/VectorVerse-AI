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


@pytest.fixture
def sqlite_db():
    """Replace the PostgreSQL session with an in-memory SQLite database for one test."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.database.base import Base  # same import as in models/document.py
    from app.database.session import get_db
    from app.main import app
    from app.models.document import Chunk, ChunkEmbedding, Document
    from app.models.experiment import Experiment
    from app.models.user import User

    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine,
        tables=[
            User.__table__,
            Experiment.__table__,
            Document.__table__,
            Chunk.__table__,
            ChunkEmbedding.__table__,
        ],
    )
    Session = sessionmaker(bind=engine, autoflush=False)

    def override():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    yield Session
    app.dependency_overrides.pop(get_db, None)
    engine.dispose()