import time
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.errors import http_error
from app.api.routes.documents import _embed  # same embedding helper as the document routes
from app.core.config import get_settings
from app.database.session import get_db
from app.models.document import Chunk
from app.schemas.advanced_search import (
    AdvancedHit,
    AdvancedSearchRequest,
    AdvancedSearchResponse,
    Timings,
)
from app.services.advanced_search import FusedItem, fuse, keyword_search, threshold_keeps
from app.services.experiment_service import log_experiment
from app.services.reranker_service import (
    RerankerError,
    RerankerLoadError,
    UnknownRerankerError,
    rerank_scores,
)
from app.vectorstores.base import SearchHit, VectorStoreError
from app.vectorstores.registry import get_provider

router = APIRouter(prefix="/search", tags=["Advanced Search"])

MAX_CANDIDATES = 50
MAX_RERANK_POOL = 30


def _number(metadata: dict[str, Any], key: str) -> Optional[int]:
    raw = metadata.get(key)  # Pinecone returns numbers as decimals
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw)
    return None


def _vector_key(hit: SearchHit) -> str:
    chunk_id = _number(hit.metadata, "chunk_id")
    return f"c{chunk_id}" if chunk_id is not None else f"o{hit.record_id}"


def run_advanced_search(
    body: AdvancedSearchRequest, db: Session, *, log: bool = True
):
    settings = get_settings()
    need_vector = body.mode in ("vector", "hybrid")
    need_keyword = body.mode in ("keyword", "hybrid")
    candidates = min(MAX_CANDIDATES, max(body.k * 3, 20))
    timings = Timings()
    warnings: list[str] = []
    filter_mode = "none"
    metric: Optional[str] = None
    higher_is_better: Optional[bool] = None
    approximate: Optional[bool] = None
    threshold_rule: Optional[str] = None

    # ---------- vector side ----------
    vector_by_key: dict[str, tuple[int, SearchHit]] = {}
    vector_scores: list[float] = []
    dropped = 0
    filtered_out = 0
    if need_vector:
        try:
            provider = get_provider(body.provider)
            index = provider.get_index(body.index_name)
            can_filter = bool(provider.capabilities().get("metadata_filtering"))
            info = index.info()
            batch = _embed([body.query], info["model_id"])
            timings.embed_ms = round(batch.encode_ms, 2)

            where = None
            if len(body.doc_ids) == 1 and can_filter:
                where = {"doc_id": body.doc_ids[0]}
                filter_mode = "pre"
            result = index.search(batch.vectors[0], candidates, {}, where)
        except VectorStoreError as exc:
            raise http_error(exc) from exc
        timings.vector_ms = result.latency_ms
        metric, higher_is_better, approximate = result.metric, result.higher_is_better, result.approximate

        hits = list(result.hits)
        if body.doc_ids and where is None:
            filter_mode = "post"
            allowed = set(body.doc_ids)
            kept = [h for h in hits if _number(h.metadata, "doc_id") in allowed]
            filtered_out = len(hits) - len(kept)
            hits = kept
            warnings.append(
                "Post-filter: this database searched all documents first and VectorVerse removed "
                "the other documents afterwards, so fewer than the requested results can remain."
            )

        vector_scores = [h.score for h in hits]
        if body.score_threshold is not None:
            kept = [h for h in hits if threshold_keeps(h.score, body.score_threshold, higher_is_better)]
            dropped = len(hits) - len(kept)
            hits = kept
            threshold_rule = (
                f"Kept vector results with score {'>=' if higher_is_better else '<='} "
                f"{body.score_threshold} ({metric}: {'higher' if higher_is_better else 'lower'} is closer)."
            )
        for rank, hit in enumerate(hits, start=1):
            vector_by_key.setdefault(_vector_key(hit), (rank, hit))
    elif body.score_threshold is not None:
        warnings.append("The score threshold applies to vector results, so it was ignored in keyword mode.")

    # ---------- keyword side ----------
    keyword_by_key: dict[str, tuple[int, float]] = {}
    keyword_engine: Optional[str] = None
    if need_keyword:
        started = time.perf_counter()
        try:
            pairs, keyword_engine = keyword_search(
                db, provider=body.provider, index_name=body.index_name, query=body.query,
                limit=candidates, doc_ids=body.doc_ids, language=body.keyword_language,
            )
        except Exception as exc:  # database errors must not leak details
            raise HTTPException(status_code=500, detail="Keyword search failed.") from exc
        timings.keyword_ms = round((time.perf_counter() - started) * 1000, 2)
        keyword_by_key = {f"c{cid}": (rank, score) for rank, (cid, score) in enumerate(pairs, start=1)}
        if body.doc_ids:
            filter_mode = filter_mode if filter_mode != "none" else "pre"
    if body.mode != "hybrid" and body.alpha != 0.5:
        warnings.append("The vector/keyword weight only matters in hybrid mode.")

    # ---------- combine ----------
    if body.mode == "hybrid":
        ordered = fuse(list(vector_by_key), list(keyword_by_key), body.alpha)
    elif body.mode == "vector":
        ordered = [FusedItem(key, 0.0, rank, None) for key, (rank, _) in vector_by_key.items()]
    else:
        ordered = [FusedItem(key, 0.0, None, rank) for key, (rank, _) in keyword_by_key.items()]

    pool_size = min(MAX_RERANK_POOL, max(body.k, 20)) if body.rerank else body.k
    pool = ordered[:pool_size]

    # ---------- load chunks from PostgreSQL ----------
    started = time.perf_counter()
    chunk_ids = [int(item.key[1:]) for item in pool if item.key.startswith("c")]
    chunks = {}
    if chunk_ids:
        chunks = {
            c.id: c
            for c in db.scalars(
                select(Chunk).options(joinedload(Chunk.document)).where(Chunk.id.in_(chunk_ids))
            )
        }
    timings.db_ms = round((time.perf_counter() - started) * 1000, 2)

    built: list[AdvancedHit] = []
    for item in pool:
        vector = vector_by_key.get(item.key)
        keyword = keyword_by_key.get(item.key)
        chunk = chunks.get(int(item.key[1:])) if item.key.startswith("c") else None
        if chunk is None and vector is None:
            continue
        common: dict[str, Any] = dict(
            vector_record_id=vector[1].record_id if vector else None,
            vector_rank=item.vector_rank,
            vector_score=vector[1].score if vector else None,
            keyword_rank=item.keyword_rank,
            keyword_score=round(keyword[1], 6) if keyword else None,
            fused_score=round(item.score, 6) if body.mode == "hybrid" else None,
        )
        if chunk is None:  # orphan: the vector exists, its PostgreSQL row does not
            built.append(AdvancedHit(rank=0, text=vector[1].text, orphan=True, **common))
        else:
            built.append(AdvancedHit(
                rank=0, text=chunk.text, orphan=False, document_id=chunk.document_id,
                document_title=chunk.document.title, chunk_id=chunk.id,
                chunk_index=chunk.chunk_index, char_start=chunk.char_start,
                char_end=chunk.char_end, **common,
            ))

    # ---------- rerank ----------
    reranked = False
    if body.rerank and built:
        try:
            scores, timings.rerank_ms = rerank_scores(
                body.query, [h.text for h in built], settings.reranker_model
            )
        except UnknownRerankerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RerankerLoadError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RerankerError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        timings.rerank_ms = round(timings.rerank_ms, 2)
        order = sorted(range(len(built)), key=lambda i: (-scores[i], i))
        for position, i in enumerate(range(len(built)), start=1):
            built[i].rank_before_rerank = position
            built[i].rerank_score = round(scores[i], 6)
        built = [built[i] for i in order]
        reranked = True

    final = built[: body.k]
    for position, hit in enumerate(final, start=1):
        hit.rank = position

    if log:
        log_experiment(
            db, module="advanced_search", name=f"Advanced search ({body.mode})",
            parameters={"provider": body.provider, "index": body.index_name, "query": body.query,
                        "mode": body.mode, "k": body.k, "alpha": body.alpha,
                        "threshold": body.score_threshold, "doc_ids": body.doc_ids,
                        "rerank": body.rerank, "language": body.keyword_language},
            result={"hits": len(final), "filter_mode": filter_mode, "engine": keyword_engine},
            duration_ms=timings.embed_ms + timings.vector_ms + timings.keyword_ms
            + timings.db_ms + timings.rerank_ms,
        )
    return AdvancedSearchResponse(
        query=body.query, mode=body.mode, metric=metric, higher_is_better=higher_is_better,
        approximate=approximate, keyword_engine=keyword_engine, filter_mode=filter_mode,
        threshold_rule=threshold_rule, vector_candidates=len(vector_scores),
        vector_dropped_by_threshold=dropped, filtered_out=filtered_out,
        keyword_candidates=len(keyword_by_key), vector_scores=vector_scores, reranked=reranked,
        reranker_model=settings.reranker_model if reranked else None, hits=final,
        timings=timings, warnings=warnings,
    )


@router.post("/advanced", response_model=AdvancedSearchResponse)
def advanced_search(body: AdvancedSearchRequest, db: Session = Depends(get_db)):
    return run_advanced_search(body, db)