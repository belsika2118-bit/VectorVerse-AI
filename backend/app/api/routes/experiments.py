from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.experiments import ExperimentSummary
from app.services.experiment_service import get_experiment_summary

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.get("/summary", response_model=ExperimentSummary)
def experiment_summary(db: Session = Depends(get_db)):
    try:
        return get_experiment_summary(db)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable.") from exc