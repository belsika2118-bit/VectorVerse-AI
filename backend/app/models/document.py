from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import relationship

# Use the SAME Base import as your Phase 2 experiment model.
from app.database.base import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    title = Column(String(200), nullable=False)
    filename = Column(String(255), nullable=False)
    content_type = Column(String(100), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False, unique=True)
    text_chars = Column(Integer, nullable=False)
    chunk_strategy = Column(String(20), nullable=False)
    chunk_size = Column(Integer, nullable=False)
    chunk_overlap = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    chunks = relationship(
        "Chunk", back_populates="document", cascade="all, delete-orphan",
        order_by="Chunk.chunk_index",
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "chunk_index", name="uq_chunk_position"),)

    id = Column(Integer, primary_key=True)
    document_id = Column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    char_start = Column(Integer, nullable=False)
    char_end = Column(Integer, nullable=False)
    word_count = Column(Integer, nullable=False)

    document = relationship("Document", back_populates="chunks")
    embeddings = relationship("ChunkEmbedding", cascade="all, delete-orphan")


class ChunkEmbedding(Base):
    """Links one chunk to its vector in one vector index."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        UniqueConstraint("chunk_id", "provider", "index_name", name="uq_chunk_per_index"),
        Index("ix_chunk_embeddings_record", "provider", "index_name", "record_id"),
    )

    id = Column(Integer, primary_key=True)
    chunk_id = Column(
        Integer, ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider = Column(String(20), nullable=False)
    index_name = Column(String(50), nullable=False)
    record_id = Column(String(100), nullable=False)
    model_id = Column(String(200), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)