"""Pieces of advanced search: thresholds, fusion and keyword search.

threshold_keeps, fuse and tokenize are pure functions: easy to test.
keyword_search uses PostgreSQL full-text search in production. On any other
database (our SQLite tests) it falls back to simple word counting, and the
response says which engine ran.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import func, literal_column, select
from sqlalchemy.orm import Session

from app.models.document import Chunk, ChunkEmbedding

RRF_K = 60
FTS_LANGUAGES = ("english", "simple")

# Script-agnostic: split on whitespace and punctuation only, so Tamil words stay whole.
_SPLIT = re.compile(r"[\s.,;:!?()\[\]{}\"'“”‘’/\\|<>=+*&^%$#@~`-]+")
_STOP = {"the", "and", "for", "are", "was", "were", "with", "that", "this", "from", "have",
         "has", "had", "not", "but", "you", "your", "can", "how", "what", "when", "where", "why"}


def tokenize(text: str) -> list[str]:
    return [t for t in _SPLIT.split(text.lower()) if t]


def threshold_keeps(score: float, threshold: float, higher_is_better: bool) -> bool:
    """Cosine and dot: keep scores >= threshold. Euclidean and Manhattan: keep scores <= threshold."""
    return score >= threshold if higher_is_better else score <= threshold


@dataclass(frozen=True)
class FusedItem:
    key: str
    score: float
    vector_rank: Optional[int]
    keyword_rank: Optional[int]


def fuse(
    vector_keys: list[str], keyword_keys: list[str], alpha: float, k0: int = RRF_K
) -> list[FusedItem]:
    """Reciprocal Rank Fusion. alpha is the share of vector search (1 = vector only)."""
    scores: dict[str, float] = {}
    vector_rank: dict[str, int] = {}
    keyword_rank: dict[str, int] = {}
    for rank, key in enumerate(vector_keys, start=1):
        vector_rank[key] = rank
        scores[key] = scores.get(key, 0.0) + alpha / (k0 + rank)
    for rank, key in enumerate(keyword_keys, start=1):
        keyword_rank[key] = rank
        scores[key] = scores.get(key, 0.0) + (1.0 - alpha) / (k0 + rank)

    items = [
        FusedItem(key, scores[key], vector_rank.get(key), keyword_rank.get(key)) for key in scores
    ]

    def order(item: FusedItem) -> tuple[float, int, str]:
        best_rank = min(r for r in (item.vector_rank, item.keyword_rank) if r is not None)
        return (-item.score, best_rank, item.key)  # deterministic ties

    return sorted(items, key=order)


def _scope(stmt, provider: str, index_name: str, doc_ids: list[int]):
    """Only chunks that are linked to this vector index (and optionally these documents)."""
    stmt = stmt.join(ChunkEmbedding, ChunkEmbedding.chunk_id == Chunk.id).where(
        ChunkEmbedding.provider == provider, ChunkEmbedding.index_name == index_name
    )
    if doc_ids:
        stmt = stmt.where(Chunk.document_id.in_(doc_ids))
    return stmt


def keyword_search(
    db: Session,
    *,
    provider: str,
    index_name: str,
    query: str,
    limit: int,
    doc_ids: list[int],
    language: str,
) -> tuple[list[tuple[int, float]], str]:
    """Return ([(chunk_id, score), ...] best first, engine name)."""
    if language not in FTS_LANGUAGES:  # also protects the f-string below
        raise ValueError(f"Unknown keyword language '{language}'.")

    if db.get_bind().dialect.name == "postgresql":
        config = literal_column(f"'{language}'::regconfig")
        document = func.to_tsvector(config, Chunk.text)
        parsed = func.websearch_to_tsquery(config, query)
        rank = func.ts_rank_cd(document, parsed)
        stmt = _scope(select(Chunk.id, rank).where(document.op("@@")(parsed)),
                      provider, index_name, doc_ids)
        stmt = stmt.order_by(rank.desc(), Chunk.id).limit(limit)
        return [(cid, float(score)) for cid, score in db.execute(stmt)], "postgresql-fts"

    # Fallback for tests and other databases: count query words in each chunk.
    terms = {t for t in tokenize(query) if t not in _STOP}
    rows = db.execute(_scope(select(Chunk.id, Chunk.text), provider, index_name, doc_ids)).all()
    scored: list[tuple[int, float]] = []
    for chunk_id, text in rows:
        counts = Counter(tokenize(text))
        score = sum(counts[t] for t in terms)
        if score > 0:
            scored.append((chunk_id, float(score)))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:limit], "python-fallback"