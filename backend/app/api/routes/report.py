from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.report import ReportRequest
from app.services import history_reader as reader
from app.services.report_core import build_report

router = APIRouter(prefix="/report", tags=["Report"])


def _environment() -> dict:
    try:
        from app.services.benchmark_runner import environment
        return environment()
    except Exception:  # the report still works without machine info
        return {}


@router.post("/preview")
def preview(body: ReportRequest, db: Session = Depends(get_db)):
    runs, missing = [], []
    for run_id in body.run_ids:
        run = reader.get_run(db, run_id)
        if run is None:
            missing.append(run_id)
        else:
            runs.append(run)
    if not runs:
        raise HTTPException(status_code=404, detail="None of the selected runs exist (they may have been deleted).")
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    markdown = build_report(body.title, body.notes, runs, _environment(), generated)
    return {"markdown": markdown, "included": len(runs), "missing_ids": missing}