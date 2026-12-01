from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

# app/core/config.py -> parents[2] is the "backend" folder.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings, loaded from environment variables or the .env file."""

    app_name: str = "VectorVerse AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    frontend_origin: str = "http://localhost:5173"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "vectorverse"
    postgres_password: str = ""
    postgres_db: str = "vectorverse_db"

    # Must be one of the models listed in embedding_service.MODEL_CATALOG.
    embedding_default_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Local data (vector indexes, later uploads). Relative paths start at backend/.
    storage_dir: str = "storage"
    qdrant_url: str = ""
    qdrant_api_key: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        """SQLAlchemy URL using the psycopg (v3) driver."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    @property
    def faiss_dir(self) -> Path:
        base = Path(self.storage_dir)
        if not base.is_absolute():
            base = BACKEND_DIR / base
        return base / "faiss"

    @property
    def qdrant_dir(self) -> Path:
        base = Path(self.storage_dir)
        if not base.is_absolute():
            base = BACKEND_DIR / base
        return base / "qdrant"

    @property
    def qdrant_meta_dir(self) -> Path:
        base = Path(self.storage_dir)
        if not base.is_absolute():
            base = BACKEND_DIR / base
        return base / "qdrant-meta"


@lru_cache
def get_settings() -> Settings:
    """Create the Settings object once and reuse it."""
    return Settings()