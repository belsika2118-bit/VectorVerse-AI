import hashlib
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, joinedload

from app.api.errors import http_error
from app.database.session import get_db
from app.models.document import Chunk, ChunkEmbedding, Document
from app.schemas.documents import (
    ChunkListResponse,
    ChunkContextItem,
    ChunkContextResponse,
    ChunkOut,
    ChunkPreviewItem,
    ChunkPreviewRequest,
    ChunkPreviewResponse,
    ChunkSettings,
    DeleteDocumentResponse,
    DocSearchHit,
    DocSearchRequest,
    DocSearchResponse,
    DocumentOut,
    IndexDocumentRequest,
    IndexDocumentResponse,
    IndexTarget,
    RemoveFromIndexResponse,
    SearchTargetOut,
)
from app.services import embedding_service as es
from app.services.chunking import chunk_text
from app.services.document_parser import (
    MAX_UPLOAD_BYTES,
    DocumentError,
    extract_text,
    safe_filename,
)
from app.services.document_service import forget_index_links, links_for_document, remove_vectors
from app.services.experiment_service import log_experiment
from app.services.highlight import find_highlights
from app.vectorstores.base import VectorStoreError
from app.vectorstores.registry import get_provider

router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_DOCUMENTS = 50
MAX_CHUNKS_PER_DOCUMENT = 500
BATCH = 50
CONTENT_TYPES = {".txt": "text/plain", ".md": "text/markdown", ".pdf": "application/pdf"}

# Plain `def` everywhere: parsing, embedding and the database driver are synchronous.


def _embed(texts: list[str], model_id: str | None) -> es.EmbeddingBatch:
    try:
        return es.embed_texts(texts, model_id)
    except es.UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except es.ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _get_document(db: Session, document_id: int) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


def _outs(db: Session, documents: list[Document]) -> list[DocumentOut]:
    ids = [d.id for d in documents]
    if not ids:
        return []
    counts = dict(
        db.execute(
            select(Chunk.document_id, func.count(Chunk.id))
            .where(Chunk.document_id.in_(ids))
            .group_by(Chunk.document_id)
        ).all()
    )
    targets: dict[int, list[IndexTarget]] = {}
    rows = db.execute(
        select(
            Chunk.document_id, ChunkEmbedding.provider, ChunkEmbedding.index_name,
            func.count(ChunkEmbedding.id),
        )
        .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
        .where(Chunk.document_id.in_(ids))
        .group_by(Chunk.document_id, ChunkEmbedding.provider, ChunkEmbedding.index_name)
        .order_by(ChunkEmbedding.provider, ChunkEmbedding.index_name)
    ).all()
    for document_id, provider, index_name, n in rows:
        targets.setdefault(document_id, []).append(
            IndexTarget(provider=provider, index_name=index_name, chunks=n)
        )
    return [
        DocumentOut(
            id=d.id, title=d.title, filename=d.filename, content_type=d.content_type,
            size_bytes=d.size_bytes, text_chars=d.text_chars,
            chunk_strategy=d.chunk_strategy, chunk_size=d.chunk_size,
            chunk_overlap=d.chunk_overlap, chunk_count=counts.get(d.id, 0),
            created_at=d.created_at.isoformat() if d.created_at else "",
            indexed_in=targets.get(d.id, []),
        )
        for d in documents
    ]


# ---------- upload, list, inspect ----------

@router.post("", response_model=DocumentOut, status_code=201)
def upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    chunk_strategy: str = Form("paragraph"),
    chunk_size: int = Form(800),
    chunk_overlap: int = Form(100),
    db: Session = Depends(get_db),
):
    try:
        settings = ChunkSettings(
            chunk_strategy=chunk_strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()[0]["msg"]) from exc

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 2 MB.")
    filename = safe_filename(file.filename or "")
    try:
        text = extract_text(filename, data)
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    digest = hashlib.sha256(data).hexdigest()
    existing = db.scalar(select(Document).where(Document.sha256 == digest))
    if existing is not None:
        raise HTTPException(
            status_code=409, detail=f"This file was already uploaded as document {existing.id}."
        )
    if db.scalar(select(func.count(Document.id))) >= MAX_DOCUMENTS:
        raise HTTPException(status_code=400, detail=f"At most {MAX_DOCUMENTS} documents are allowed.")

    chunks = chunk_text(
        text, settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="The text produced no chunks.")
    if len(chunks) > MAX_CHUNKS_PER_DOCUMENT:
        raise HTTPException(
            status_code=400,
            detail=f"This would create {len(chunks)} chunks (limit {MAX_CHUNKS_PER_DOCUMENT}). "
                   "Use a larger chunk size.",
        )

    stem = filename.rsplit(".", 1)[0]
    document = Document(
        title=(title.strip()[:200] or stem[:200] or "Untitled"),
        filename=filename,
        content_type=CONTENT_TYPES.get("." + filename.rsplit(".", 1)[-1].lower(), "text/plain"),
        size_bytes=len(data),
        sha256=digest,
        text_chars=len(text),
        chunk_strategy=settings.chunk_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        chunks=[
            Chunk(
                chunk_index=c.index, text=c.text, char_start=c.start, char_end=c.end,
                word_count=c.word_count,
            )
            for c in chunks
        ],
    )
    db.add(document)
    try:
        db.commit()
    except IntegrityError as exc:  # two identical uploads racing each other
        db.rollback()
        raise HTTPException(status_code=409, detail="This file was already uploaded.") from exc
    db.refresh(document)
    return _outs(db, [document])[0]


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    documents = list(db.scalars(select(Document).order_by(Document.id.desc())))
    return _outs(db, documents)


@router.get("/targets", response_model=list[SearchTargetOut])
def search_targets(db: Session = Depends(get_db)):
    rows = db.execute(
        select(
            ChunkEmbedding.provider,
            ChunkEmbedding.index_name,
            func.count(ChunkEmbedding.id),
            func.count(func.distinct(Chunk.document_id)),
            func.max(ChunkEmbedding.model_id),
        )
        .join(Chunk, Chunk.id == ChunkEmbedding.chunk_id)
        .group_by(ChunkEmbedding.provider, ChunkEmbedding.index_name)
        .order_by(ChunkEmbedding.provider, ChunkEmbedding.index_name)
    ).all()
    return [
        SearchTargetOut(
            provider=provider,
            index_name=index_name,
            chunks=chunks,
            documents=documents,
            model_id=model_id,
        )
        for provider, index_name, chunks, documents, model_id in rows
    ]


@router.post("/chunk-preview", response_model=ChunkPreviewResponse)
def chunk_preview(body: ChunkPreviewRequest):
    """Chunking Lab: no database, no files. Shows how a text would be split."""
    chunks = chunk_text(body.text, body.chunk_strategy, body.chunk_size, body.chunk_overlap)
    return ChunkPreviewResponse(
        total_chunks=len(chunks),
        shown=min(len(chunks), 100),
        average_chars=round(sum(len(c.text) for c in chunks) / len(chunks), 1) if chunks else 0.0,
        chunks=[
            ChunkPreviewItem(
                index=c.index, text=c.text, char_start=c.start, char_end=c.end,
                word_count=c.word_count,
            )
            for c in chunks[:100]
        ],
    )


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_chunks(
    document_id: int,
    offset: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    _get_document(db, document_id)
    total = db.scalar(select(func.count(Chunk.id)).where(Chunk.document_id == document_id))
    rows = db.scalars(
        select(Chunk).where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index).offset(offset).limit(limit)
    )
    return ChunkListResponse(
        total=total, offset=offset,
        items=[
            ChunkOut(
                id=c.id, chunk_index=c.chunk_index, text=c.text, char_start=c.char_start,
                char_end=c.char_end, word_count=c.word_count,
            )
            for c in rows
        ],
    )


@router.get("/chunks/{chunk_id}/context", response_model=ChunkContextResponse)
def chunk_context(
    chunk_id: int,
    before: int = Query(1, ge=0, le=3),
    after: int = Query(1, ge=0, le=3),
    db: Session = Depends(get_db),
):
    focus = db.scalar(
        select(Chunk).options(joinedload(Chunk.document)).where(Chunk.id == chunk_id)
    )
    if focus is None:
        raise HTTPException(status_code=404, detail="Chunk not found.")

    total_chunks = db.scalar(
        select(func.count(Chunk.id)).where(Chunk.document_id == focus.document_id)
    )
    rows = list(db.scalars(
        select(Chunk)
        .where(
            Chunk.document_id == focus.document_id,
            Chunk.chunk_index >= max(0, focus.chunk_index - before),
            Chunk.chunk_index <= focus.chunk_index + after,
        )
        .order_by(Chunk.chunk_index)
    ))
    items = [
        ChunkOut(
            id=chunk.id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            word_count=chunk.word_count,
        )
        for chunk in rows
    ]
    return ChunkContextResponse(
        focus_chunk_id=focus.id,
        items=items,
        document_id=focus.document_id,
        document_title=focus.document.title,
        total_chunks=total_chunks,
        chunks=[
            ChunkContextItem(
                id=chunk.id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                is_target=chunk.id == focus.id,
            )
            for chunk in rows
        ],
    )


# ---------- indexing into vector stores ----------

@router.post("/{document_id}/index", response_model=IndexDocumentResponse)
def index_document(
    document_id: int, body: IndexDocumentRequest, db: Session = Depends(get_db)
):
    document = _get_document(db, document_id)
    try:
        index = get_provider(body.provider).get_index(body.index_name)
    except VectorStoreError as exc:
        raise http_error(exc) from exc
    info = index.info()
    model_id = info["model_id"]  # always the index's own model

    chunks = list(
        db.scalars(
            select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
        )
    )
    done = set(
        db.scalars(
            select(ChunkEmbedding.chunk_id).where(
                ChunkEmbedding.provider == body.provider,
                ChunkEmbedding.index_name == body.index_name,
                ChunkEmbedding.chunk_id.in_([c.id for c in chunks]),
            )
        )
    )
    if done and info["count"] == 0:
        # The index was emptied or recreated behind our back: the old links are stale.
        forget_index_links(db, body.provider, body.index_name)
        done = set()
    todo = [c for c in chunks if c.id not in done]

    embed_ms = index_ms = 0.0
    indexed = 0
    for start in range(0, len(todo), BATCH):
        part = todo[start: start + BATCH]
        batch = _embed([c.text for c in part], model_id)
        t0 = time.perf_counter()
        try:
            ids = index.add(
                [c.text for c in part],
                batch.vectors,
                [{"doc_id": document.id, "chunk_id": c.id, "chunk_index": c.chunk_index}
                 for c in part],
            )
        except VectorStoreError as exc:
            raise http_error(exc) from exc
        index_ms += (time.perf_counter() - t0) * 1000
        embed_ms += batch.encode_ms
        try:
            db.add_all(
                ChunkEmbedding(
                    chunk_id=c.id, provider=body.provider, index_name=body.index_name,
                    record_id=rid, model_id=model_id,
                )
                for c, rid in zip(part, ids)
            )
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            try:
                index.delete(ids)  # do not leave vectors that PostgreSQL does not know about
            except VectorStoreError:
                pass
            raise HTTPException(
                status_code=500,
                detail="Could not record the vector ids in PostgreSQL. This batch was removed "
                       "from the vector index again.",
            ) from exc
        indexed += len(ids)

    log_experiment(
        db, module="document_pipeline", name="Index document",
        parameters={"document_id": document_id, "provider": body.provider,
                    "index": body.index_name},
        result={"indexed": indexed, "skipped": len(chunks) - len(todo)},
        duration_ms=embed_ms + index_ms,
    )
    return IndexDocumentResponse(
        indexed=indexed, skipped=len(chunks) - len(todo), total_chunks=len(chunks),
        model_id=model_id, embed_ms=round(embed_ms, 2), index_ms=round(index_ms, 2),
    )


@router.post("/{document_id}/unindex", response_model=RemoveFromIndexResponse)
def remove_from_index(
    document_id: int, body: IndexDocumentRequest, db: Session = Depends(get_db)
):
    _get_document(db, document_id)
    links = links_for_document(db, document_id, body.provider, body.index_name)
    if not links:
        return RemoveFromIndexResponse(removed=0)
    try:
        index = get_provider(body.provider).get_index(body.index_name)
        removed, _missing = index.delete([link.record_id for link in links])
    except VectorStoreError as exc:
        raise http_error(exc) from exc
    db.execute(delete(ChunkEmbedding).where(ChunkEmbedding.id.in_([link.id for link in links])))
    db.commit()
    return RemoveFromIndexResponse(removed=removed)


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    document = _get_document(db, document_id)
    links = links_for_document(db, document_id)
    removed, failures = remove_vectors(links)  # best effort: report, do not block
    deleted_chunks = db.scalar(
        select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
    )
    db.delete(document)  # cascades to chunks and links
    db.commit()
    return DeleteDocumentResponse(
        deleted_chunks=deleted_chunks, vectors_removed=removed, cleanup_failures=failures
    )


# ---------- search: vector hit -> PostgreSQL row ----------

@router.post("/search", response_model=DocSearchResponse)
def search_documents(body: DocSearchRequest, db: Session = Depends(get_db)):
    try:
        index = get_provider(body.provider).get_index(body.index_name)
    except VectorStoreError as exc:
        raise http_error(exc) from exc
    info = index.info()
    batch = _embed([body.query], info["model_id"])
    try:
        result = index.search(batch.vectors[0], body.k, {}, body.where or None)
    except VectorStoreError as exc:
        raise http_error(exc) from exc

    t0 = time.perf_counter()
    chunk_ids: list[int] = []
    for hit in result.hits:
        raw = hit.metadata.get("chunk_id")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            chunk_ids.append(int(raw))  # Pinecone returns numbers as decimals
    rows = {}
    if chunk_ids:
        rows = {
            c.id: c
            for c in db.scalars(
                select(Chunk).options(joinedload(Chunk.document)).where(Chunk.id.in_(chunk_ids))
            )
        }
    db_ms = (time.perf_counter() - t0) * 1000

    hits = []
    for hit in result.hits:
        raw = hit.metadata.get("chunk_id")
        chunk = rows.get(int(raw)) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None
        if chunk is None:  # orphan: the vector exists, its PostgreSQL row does not
            hits.append(DocSearchHit(
                rank=hit.rank, score=hit.score, text=hit.text, orphan=True,
                highlights=find_highlights(hit.text, body.query),
                vector_record_id=hit.record_id,
            ))
        else:
            hits.append(DocSearchHit(
                rank=hit.rank, score=hit.score, text=chunk.text, orphan=False,
                highlights=find_highlights(chunk.text, body.query),
                document_id=chunk.document_id, document_title=chunk.document.title,
                chunk_id=chunk.id, chunk_index=chunk.chunk_index,
                char_start=chunk.char_start, char_end=chunk.char_end,
                vector_record_id=hit.record_id,
            ))
    log_experiment(
        db, module="document_pipeline", name="Search documents",
        parameters={"provider": body.provider, "index": body.index_name, "query": body.query,
                    "k": body.k, "where": body.where},
        result={"hits": len(hits), "orphans": sum(h.orphan for h in hits)},
        duration_ms=result.latency_ms,
    )
    return DocSearchResponse(
        query=body.query, metric=result.metric, higher_is_better=result.higher_is_better,
        approximate=result.approximate, hits=hits, embed_ms=round(batch.encode_ms, 2),
        search_ms=result.latency_ms, db_ms=round(db_ms, 2),
    )   