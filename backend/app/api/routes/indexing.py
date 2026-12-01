from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.errors import http_error
from app.database.session import get_db
from app.schemas.indexing import IndexExperimentRequest, IndexExperimentResponse
from app.services.experiment_service import log_experiment
from app.vectorstores.base import VectorStoreError
from app.vectorstores.faiss_experiment import run_faiss_experiment

router = APIRouter(prefix="/indexing", tags=["Vector Indexing"])


@router.post("/faiss/experiment", response_model=IndexExperimentResponse)
def faiss_experiment(body: IndexExperimentRequest, db: Session = Depends(get_db)):
    """Build Flat, HNSW and IVF indexes on a synthetic dataset and measure them.

    Plain `def`: this is a long CPU-bound job, so FastAPI runs it in a worker thread.
    """
    try:
        outcome = run_faiss_experiment(body)
    except VectorStoreError as exc:
        raise http_error(exc) from exc

    log_experiment(
        db,
        module="indexing_studio",
        name="FAISS index experiment",
        parameters=body.model_dump(),
        result={
            "summary": [
                {"label": r["label"], "recall_at_k": r["recall_at_k"],
                 "avg_latency_ms": r["avg_latency_ms"]}
                for r in outcome["results"]
            ]
        },
        duration_ms=outcome["total_ms"],
    )
    return outcome