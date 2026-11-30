from typing import Any, Optional

from sqlalchemy import Boolean, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, TimestampMixin


class EmbeddingModelConfig(TimestampMixin, Base):
    __tablename__ = "embedding_model_configs"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    provider: Mapped[str] = mapped_column(String(50), default="sentence-transformers")
    model_id: Mapped[str] = mapped_column(String(255))
    # Read from the real model output at runtime, never assumed.
    dimension: Mapped[Optional[int]] = mapped_column(Integer)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    extra: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)


class VectorDatabaseConfig(TimestampMixin, Base):
    __tablename__ = "vector_database_configs"

    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(30))  # faiss|chroma|qdrant|pinecone
    display_name: Mapped[str] = mapped_column(String(100))
    # NON-SECRET settings only (paths, host, port). API keys live in backend
    # environment variables and are NEVER stored in the database.
    settings: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True)


class CollectionMetadata(TimestampMixin, Base):
    """Describes a collection/index that physically lives in a vector database."""

    __tablename__ = "collection_metadata"
    __table_args__ = (
        UniqueConstraint("user_id", "vector_database_id", "name"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    vector_database_id: Mapped[int] = mapped_column(
        ForeignKey("vector_database_configs.id", ondelete="CASCADE")
    )
    embedding_model_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("embedding_model_configs.id", ondelete="SET NULL")
    )
    name: Mapped[str] = mapped_column(String(100))
    # The name used inside the vector database (may be namespaced per user).
    external_name: Mapped[str] = mapped_column(String(150))
    dimension: Mapped[int] = mapped_column(Integer)
    distance_metric: Mapped[str] = mapped_column(String(20))  # cosine|euclidean|dot
    index_type: Mapped[Optional[str]] = mapped_column(String(30))  # flat|hnsw|ivf...
    vector_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="active")