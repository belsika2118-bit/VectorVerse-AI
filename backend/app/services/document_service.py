"""Helpers that keep PostgreSQL and the vector stores consistent."""

import logging

from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.document import Chunk, ChunkEmbedding
from app.vectorstores.base import VectorStoreError
from app.vectorstores.registry import get_provider

logger = logging.getLogger(__name__)


def links_for_document(
    db: Session, document_id: int, provider: str | None = None, index_name: str | None = None
) -> list[ChunkEmbedding]:
    stmt = (
        select(ChunkEmbedding)
        .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
        .where(Chunk.document_id == document_id)
    )
    if provider is not None and index_name is not None:
        stmt = stmt.where(ChunkEmbedding.provider == provider, ChunkEmbedding.index_name == index_name)
    return list(db.scalars(stmt))


def remove_vectors(links: list[ChunkEmbedding]) -> tuple[int, list[str]]:
    """Best effort: delete vectors from every index they live in. Returns (removed, failures)."""
    groups: dict[tuple[str, str], list[str]] = {}
    for link in links:
        groups.setdefault((link.provider, link.index_name), []).append(link.record_id)
    removed = 0
    failures: list[str] = []
    for (provider, name), record_ids in groups.items():
        try:
            deleted, _missing = get_provider(provider).get_index(name).delete(record_ids)
            removed += deleted
        except VectorStoreError as exc:
            failures.append(f"{provider}/{name}: {exc}")
    return removed, failures


def forget_index_links(
    db: Session, provider: str, index_name: str, record_ids: list[str] | None = None
) -> None:
    """Remove link rows after an index (or some of its records) was deleted elsewhere.

    Best effort on purpose: the vector operation already succeeded, and search
    tolerates orphans, so a database hiccup here must not turn it into an error.
    """
    try:
        stmt = delete(ChunkEmbedding).where(
            ChunkEmbedding.provider == provider, ChunkEmbedding.index_name == index_name
        )
        if record_ids is not None:
            stmt = stmt.where(ChunkEmbedding.record_id.in_(record_ids))
        db.execute(stmt)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.warning("Could not clean up document links for %s/%s", provider, index_name)