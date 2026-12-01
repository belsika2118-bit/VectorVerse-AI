from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.embeddings import (
    CompareRequest,
    CompareResponse,
    EmbeddingItem,
    EmbedRequest,
    EmbedResponse,
    ModelListResponse,
    PairScore,
)
from app.services import embedding_service as es
from app.services.experiment_service import log_experiment

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])


def _embed_or_http_error(texts: list[str], model_id: str | None) -> es.EmbeddingBatch:
    try:
        return es.embed_texts(texts, model_id)
    except es.UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except es.ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# Plain `def`: model inference is CPU-bound and synchronous, so FastAPI runs it
# in a worker thread and the server stays responsive.

@router.get("/models", response_model=ModelListResponse)
def list_models():
    default_id, models = es.list_models()
    return ModelListResponse(default_model_id=default_id, models=models)


@router.post("/generate", response_model=EmbedResponse)
def generate(body: EmbedRequest, db: Session = Depends(get_db)):
    batch = _embed_or_http_error(body.texts, body.model_id)

    limit = batch.max_seq_length
    items = [
        EmbeddingItem(
            text=text,
            dimension=batch.dimension,
            token_count=tokens,
            truncated=limit is not None and tokens > limit,
            norm=round(float(sum(v * v for v in row) ** 0.5), 6),
            values=[round(float(v), 6) for v in row],
        )
        for text, tokens, row in zip(body.texts, batch.token_counts, batch.vectors)
    ]

    # We log WHAT was done, never the vectors themselves.
    log_experiment(
        db,
        module="embedding_studio",
        name="Generate embeddings",
        parameters={"texts": body.texts, "model_id": batch.model_id},
        result={"dimension": batch.dimension, "count": len(items)},
        duration_ms=batch.encode_ms,
    )
    return EmbedResponse(
        model_id=batch.model_id,
        dimension=batch.dimension,
        max_seq_length=batch.max_seq_length,
        items=items,
        model_load_ms=round(batch.model_load_ms, 2),
        encode_ms=round(batch.encode_ms, 2),
    )


@router.post("/compare", response_model=CompareResponse)
def compare(body: CompareRequest, db: Session = Depends(get_db)):
    batch = _embed_or_http_error(body.texts, body.model_id)
    matrix = es.cosine_matrix(batch.vectors)

    count = len(body.texts)
    pairs = [
        PairScore(a_index=i, b_index=j, cosine=round(float(matrix[i, j]), 4))
        for i in range(count)
        for j in range(i + 1, count)
    ]
    pairs.sort(key=lambda p: p.cosine, reverse=True)

    log_experiment(
        db,
        module="embedding_studio",
        name="Compare sentences",
        parameters={"texts": body.texts, "model_id": batch.model_id},
        result={
            "dimension": batch.dimension,
            "best_pair": pairs[0].model_dump() if pairs else None,
        },
        duration_ms=batch.encode_ms,
    )
    return CompareResponse(
        model_id=batch.model_id,
        dimension=batch.dimension,
        texts=body.texts,
        matrix=[[round(float(x), 4) for x in row] for row in matrix],
        pairs=pairs,
        encode_ms=round(batch.encode_ms, 2),
    )