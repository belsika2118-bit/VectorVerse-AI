import time
from dataclasses import asdict
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.similarity import (
    CandidateResult,
    MetricInfo,
    MetricListResponse,
    NumericSimilarityResponse,
    SimilaritySearchRequest,
    SimilaritySearchResponse,
)
from app.schemas.vectors import TwoVectorRequest
from app.services import embedding_service as es
from app.services import similarity_service as ss
from app.services.experiment_service import log_experiment

router = APIRouter(prefix="/similarity", tags=["Similarity"])


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 6)


# Plain `def`: embedding and NumPy work are synchronous (see Phase 5).

@router.get("/metrics", response_model=MetricListResponse)
def list_metrics():
    return MetricListResponse(metrics=[MetricInfo(**asdict(s)) for s in ss.METRICS.values()])


@router.post("/search", response_model=SimilaritySearchResponse)
def similarity_search(body: SimilaritySearchRequest, db: Session = Depends(get_db)):
    texts = [body.query, *body.candidates]
    try:
        batch = es.embed_texts(texts, body.model_id)
    except es.UnknownModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except es.ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    vectors = ss.l2_normalize(batch.vectors) if body.normalize else batch.vectors
    query_vec, matrix = vectors[0], vectors[1:]

    try:
        scores = ss.score_all(query_vec, matrix)
    except ss.SimilarityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ranks = {m: ss.rank_positions(m, scores[m]) for m in ss.METRIC_IDS}
    spec = ss.METRICS[body.metric]

    results = [
        CandidateResult(
            index=i,
            text=text,
            rank=ranks[body.metric][i],
            scores={m: _round(scores[m][i]) for m in ss.METRIC_IDS},
            ranks={m: ranks[m][i] for m in ss.METRIC_IDS},
        )
        for i, text in enumerate(body.candidates)
    ]
    results.sort(key=lambda r: (r.rank is None, r.rank or 0))

    log_experiment(
        db,
        module="similarity_playground",
        name=f"Rank sentences ({spec.label})",
        parameters={
            "query": body.query,
            "candidates": body.candidates,
            "metric": body.metric,
            "model_id": batch.model_id,
            "normalize": body.normalize,
        },
        result={"dimension": batch.dimension, "top_result": results[0].text},
        duration_ms=batch.encode_ms,
    )
    return SimilaritySearchResponse(
        model_id=batch.model_id,
        dimension=batch.dimension,
        metric=body.metric,
        kind=spec.kind,  # type: ignore[arg-type]
        higher_is_better=spec.higher_is_better,
        query=body.query,
        normalized=body.normalize,
        results=results,
        notes=ss.build_notes(query_vec, matrix, body.normalize, ranks),
        encode_ms=round(batch.encode_ms, 2),
    )


@router.post("/vectors", response_model=NumericSimilarityResponse)
def similarity_of_numbers(body: TwoVectorRequest, db: Session = Depends(get_db)):
    """Compare two hand-typed vectors with all four metrics, showing every step."""
    start = time.perf_counter()
    a = np.array(body.a, dtype=np.float64)
    b = np.array(body.b, dtype=np.float64)
    try:
        scores = ss.score_all(a, b.reshape(1, -1))
        steps = ss.explain_pair(body.a, body.b)
    except ss.SimilarityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    duration_ms = (time.perf_counter() - start) * 1000

    rounded = {m: _round(scores[m][0]) for m in ss.METRIC_IDS}
    log_experiment(
        db,
        module="similarity_playground",
        name="Compare two vectors",
        parameters={"a": body.a, "b": body.b},
        result={"scores": rounded},
        duration_ms=duration_ms,
    )
    return NumericSimilarityResponse(
        dimensions=len(body.a),
        scores=rounded,
        steps=steps,
        notes=ss.pair_notes(scores, float(np.linalg.norm(a)), float(np.linalg.norm(b))),
    )