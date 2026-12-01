import logging
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import Experiment
from app.schemas.experiments import ExperimentItem, ExperimentSummary
from app.services.user_service import find_default_user, get_default_user

logger = logging.getLogger(__name__)


def log_experiment(
    db: Session,
    *,
    module: str,
    name: str,
    parameters: dict[str, Any],
    result: dict[str, Any],
    duration_ms: float,
) -> None:
    """Save an experiment. A logging failure must never break the feature itself."""
    try:
        user = get_default_user(db)
        db.add(
            Experiment(
                user_id=user.id,
                module=module,
                name=name[:150],
                parameters=parameters,
                result=result,
                duration_ms=duration_ms,
            )
        )
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.warning("Could not save experiment", exc_info=True)


def get_experiment_summary(db: Session, recent_limit: int = 5) -> ExperimentSummary:
    user = find_default_user(db)
    if user is None:
        return ExperimentSummary(total=0, by_module={}, recent=[])

    rows = db.execute(
        select(Experiment.module, func.count())
        .where(Experiment.user_id == user.id)
        .group_by(Experiment.module)
    ).all()
    by_module = {module: count for module, count in rows}

    recent = db.scalars(
        select(Experiment)
        .where(Experiment.user_id == user.id)
        .order_by(Experiment.created_at.desc(), Experiment.id.desc())
        .limit(recent_limit)
    ).all()

    return ExperimentSummary(
        total=sum(by_module.values()),
        by_module=by_module,
        recent=[ExperimentItem.model_validate(row) for row in recent],
    )