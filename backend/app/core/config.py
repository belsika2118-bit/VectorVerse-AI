from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings, loaded from environment variables or backend/.env."""

    app_name: str = "VectorVerse AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    frontend_origin: str = "http://localhost:5173"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "vectorverse"
    postgres_password: str = ""
    postgres_db: str = "vectorverse_db"

    embedding_default_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Must be one of the models in reranker_service.RERANKER_CATALOG.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Language model for RAG. Leave llm_model empty to disable answering.
    llm_provider: str = "openai_compatible"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_timeout_s: float = 120.0

    storage_dir: str = "storage"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    def _storage_path(self, name: str) -> Path:
        base = Path(self.storage_dir)
        if not base.is_absolute():
            base = BACKEND_DIR / base
        return base / name

    @property
    def faiss_dir(self) -> Path:
        return self._storage_path("faiss")

    @property
    def chroma_dir(self) -> Path:
        return self._storage_path("chroma")

    @property
    def qdrant_dir(self) -> Path:
        return self._storage_path("qdrant")

    @property
    def qdrant_meta_dir(self) -> Path:
        return self._storage_path("qdrant-meta")

    @property
    def pinecone_meta_dir(self) -> Path:
        return self._storage_path("pinecone-meta")


@lru_cache
def get_settings() -> Settings:
    return Settings()