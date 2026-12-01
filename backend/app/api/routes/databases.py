import time

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import Path as PathParam
from sqlalchemy.orm import Session

from app.api.errors import http_error
from app.database.session import get_db
from app.schemas.databases import (
    NAME_PATTERN,
    AddRecordsRequest,
    AddRecordsResponse,
    CreateIndexRequest,
    DeleteRecordsRequest,
    DeleteRecordsResponse,
    IndexInfo,
    ProviderInfo,
    RebuildRequest,
    RecordItem,
    RecordListResponse,
    SearchHitOut,
    SearchRequest,
    SearchResponse,
)
from app.services import embedding_service as es
from app.services.document_service import forget_index_links
from app.services.experiment_service import log_experiment
from app.vectorstores.base import VectorIndex, VectorStoreError
from app.vectorstores.registry import describe_providers, get_provider

router = APIRouter(prefix="/databases", tags=["Vector Databases"])

IndexName = PathParam(..., pattern=NAME_PATTERN)


def _embed(texts: list[str], model_id: str | None) -> es.EmbeddingBatch:
    try:
        return es.embed_texts(texts, model_id)
    except es.UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except es.ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _get_index(provider: str, name: str) -> VectorIndex:
    try:
        return get_provider(provider).get_index(name)
    except VectorStoreError as exc:
        raise http_error(exc) from exc


# Plain `def` everywhere: FAISS, NumPy and the embedding model are synchronous.

@router.get("", response_model=list[ProviderInfo])
def list_providers():
    try:
        return describe_providers()
    except VectorStoreError as exc:
        raise http_error(exc) from exc


@router.get("/{provider}/indexes", response_model=list[IndexInfo])
def list_indexes(provider: str):
    try:
        return get_provider(provider).list_indexes()
    except VectorStoreError as exc:
        raise http_error(exc) from exc


@router.post("/{provider}/indexes", response_model=IndexInfo, status_code=201)
def create_index(provider: str, body: CreateIndexRequest, db: Session = Depends(get_db)):
    try:
        store = get_provider(provider)
    except VectorStoreError as exc:
        raise http_error(exc) from exc

    probe = _embed(["dimension probe"], body.model_id)
    try:
        index = store.create_index(
            name=body.name,
            model_id=probe.model_id,
            dimension=probe.dimension,
            metric=body.metric,
            index_type=body.index_type,
            params=body.params,
        )
    except VectorStoreError as exc:
        raise http_error(exc) from exc

    info = index.info()
    log_experiment(
        db, module="database_explorer", name=f"Create {provider} index",
        parameters={"name": body.name, "metric": body.metric, "index_type": body.index_type,
                    "params": info["params"], "model_id": probe.model_id},
        result={"dimension": probe.dimension}, duration_ms=probe.encode_ms,
    )
    return info


@router.get("/{provider}/indexes/{name}", response_model=IndexInfo)
def get_index_info(provider: str, name: str = IndexName):
    return _get_index(provider, name).info()


@router.delete("/{provider}/indexes/{name}", status_code=204)
def delete_index(provider: str, name: str = IndexName, db: Session = Depends(get_db)):
    try:
        get_provider(provider).delete_index(name)
    except VectorStoreError as exc:
        raise http_error(exc) from exc
    forget_index_links(db, provider, name)


@router.post("/{provider}/indexes/{name}/records", response_model=AddRecordsResponse)
def add_records(provider: str, body: AddRecordsRequest, name: str = IndexName):
    index = _get_index(provider, name)
    info = index.info()
    texts = [r.text for r in body.records]
    batch = _embed(texts, info["model_id"])

    start = time.perf_counter()
    try:
        ids = index.add(texts, batch.vectors, [r.metadata for r in body.records])
    except VectorStoreError as exc:
        raise http_error(exc) from exc
    index_ms = (time.perf_counter() - start) * 1000

    return AddRecordsResponse(
        added_ids=ids,
        count=index.info()["count"],
        dimension=batch.dimension,
        embed_ms=round(batch.encode_ms, 2),
        index_ms=round(index_ms, 2),
    )


@router.get("/{provider}/indexes/{name}/records", response_model=RecordListResponse)
def list_records(
    provider: str,
    name: str = IndexName,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    total, items = _get_index(provider, name).list_records(offset, limit)
    return RecordListResponse(
        total=total, offset=offset, items=[RecordItem(**item) for item in items]
    )


@router.post("/{provider}/indexes/{name}/records/delete", response_model=DeleteRecordsResponse)
def delete_records(provider: str, body: DeleteRecordsRequest, name: str = IndexName):
    index = _get_index(provider, name)
    try:
        deleted, missing = index.delete(body.ids)
    except VectorStoreError as exc:
        raise http_error(exc) from exc
    return DeleteRecordsResponse(deleted=deleted, missing=missing, count=index.info()["count"])


@router.post("/{provider}/indexes/{name}/search", response_model=SearchResponse)
def search_index(
    provider: str, body: SearchRequest, name: str = IndexName, db: Session = Depends(get_db)
):
    index = _get_index(provider, name)
    info = index.info()
    batch = _embed([body.query], info["model_id"])
    try:
        result = index.search(
            batch.vectors[0], body.k, body.search_params, where=body.where or None
        )
    except VectorStoreError as exc:
        raise http_error(exc) from exc

    log_experiment(
        db, module="database_explorer", name=f"Search {provider} index",
        parameters={"index": name, "query": body.query, "k": body.k,
                    "search_params": result.params_used, "where": body.where},
        result={"hits": len(result.hits), "metric": result.metric},
        duration_ms=result.latency_ms,
    )
    return SearchResponse(
        query=body.query,
        metric=result.metric,  # type: ignore[arg-type]
        higher_is_better=result.higher_is_better,
        approximate=result.approximate,
        params_used=result.params_used,
        hits=[SearchHitOut(**vars(h)) for h in result.hits],
        embed_ms=round(batch.encode_ms, 2),
        search_ms=result.latency_ms,
    )


@router.post("/{provider}/indexes/{name}/rebuild", response_model=IndexInfo)
def rebuild_index(provider: str, body: RebuildRequest, name: str = IndexName):
    index = _get_index(provider, name)
    try:
        return index.rebuild(body.index_type, body.params)
    except VectorStoreError as exc:
        raise http_error(exc) from exc
