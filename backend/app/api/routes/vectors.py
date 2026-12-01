import time
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.vectors import (
    SingleVectorRequest,
    TwoVectorRequest,
    VectorOperationResponse,
)
from app.services import vector_math_service as vm
from app.services.experiment_service import log_experiment

router = APIRouter(prefix="/vectors", tags=["Vector Fundamentals"])


def _execute(
    db: Session,
    operation: str,
    params: dict[str, Any],
    compute: Callable[[], vm.OperationResult],
) -> VectorOperationResponse:
    """Run a calculation, record it as an experiment, and build the response."""
    start = time.perf_counter()
    try:
        outcome = compute()
    except vm.VectorMathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    duration_ms = (time.perf_counter() - start) * 1000

    response = VectorOperationResponse(
        operation=outcome.operation,
        result=outcome.result,
        steps=outcome.steps,
        explanation=outcome.explanation,
        dimensions=len(next(iter(params.values()))),
    )
    log_experiment(
        db,
        module="vector_fundamentals",
        name=f"Vector {operation}",
        parameters=params,
        result={"result": outcome.result},
        duration_ms=duration_ms,
    )
    return response


# These are plain `def` (not `async def`): the math and the SQLAlchemy session
# are synchronous, so FastAPI runs them in a worker thread without blocking.

@router.post("/info", response_model=VectorOperationResponse)
def info(body: SingleVectorRequest, db: Session = Depends(get_db)):
    return _execute(db, "info", {"vector": body.vector}, lambda: vm.vector_info(body.vector))


@router.post("/magnitude", response_model=VectorOperationResponse)
def magnitude(body: SingleVectorRequest, db: Session = Depends(get_db)):
    return _execute(db, "magnitude", {"vector": body.vector}, lambda: vm.magnitude(body.vector))


@router.post("/normalize", response_model=VectorOperationResponse)
def normalize(body: SingleVectorRequest, db: Session = Depends(get_db)):
    return _execute(db, "normalize", {"vector": body.vector}, lambda: vm.normalize(body.vector))


@router.post("/add", response_model=VectorOperationResponse)
def add(body: TwoVectorRequest, db: Session = Depends(get_db)):
    return _execute(db, "add", {"a": body.a, "b": body.b}, lambda: vm.add(body.a, body.b))


@router.post("/subtract", response_model=VectorOperationResponse)
def subtract(body: TwoVectorRequest, db: Session = Depends(get_db)):
    return _execute(db, "subtract", {"a": body.a, "b": body.b}, lambda: vm.subtract(body.a, body.b))


@router.post("/dot", response_model=VectorOperationResponse)
def dot(body: TwoVectorRequest, db: Session = Depends(get_db)):
    return _execute(db, "dot", {"a": body.a, "b": body.b}, lambda: vm.dot(body.a, body.b))