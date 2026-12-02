@router.get("/targets", response_model=list[SearchTargetOut])
def search_targets(db: Session = Depends(get_db)):
    """Indexes that really contain document chunks: what the search page can search."""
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
            provider=provider, index_name=index_name, chunks=chunks, documents=documents,
            model_id=model_id,
        )
        for provider, index_name, chunks, documents, model_id in rows
    ]


@router.get("/chunks/{chunk_id}/context", response_model=ChunkContextResponse)
def chunk_context(
    chunk_id: int,
    before: int = Query(1, ge=0, le=3),
    after: int = Query(1, ge=0, le=3),
    db: Session = Depends(get_db),
):
    """A chunk plus its neighbours in the same document."""
    chunk = db.scalar(
        select(Chunk).options(joinedload(Chunk.document)).where(Chunk.id == chunk_id)
    )
    if chunk is None:
        raise HTTPException(status_code=404, detail="Chunk not found.")
    total = db.scalar(select(func.count(Chunk.id)).where(Chunk.document_id == chunk.document_id))
    neighbours = db.scalars(
        select(Chunk)
        .where(
            Chunk.document_id == chunk.document_id,
            Chunk.chunk_index >= chunk.chunk_index - before,
            Chunk.chunk_index <= chunk.chunk_index + after,
        )
        .order_by(Chunk.chunk_index)
    )
    return ChunkContextResponse(
        document_id=chunk.document_id,
        document_title=chunk.document.title,
        total_chunks=total,
        chunks=[
            ChunkContextItem(
                id=c.id, chunk_index=c.chunk_index, text=c.text, char_start=c.char_start,
                char_end=c.char_end, is_target=c.id == chunk.id,
            )
            for c in neighbours
        ],
    )