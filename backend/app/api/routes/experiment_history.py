from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.services import history_reader as reader
from app.services.history_core import diff

router = APIRouter(prefix="/history", tags=["History"])


@router.get("/modules")
def modules(db: Session = Depends(get_db)):
    return {"modules": reader.list_modules(db), "capabilities": reader.capabilities(db)}


@router.get("/runs")
def runs(
    module: Optional[str] = Query(default=None, max_length=60),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    items, total = reader.list_runs(db, module, limit, offset)
    return {"items": items, "total": total}


@router.get("/compare")
def compare(a: int, b: int, db: Session = Depends(get_db)):
    left, right = reader.get_run(db, a), reader.get_run(db, b)
    if left is None or right is None:
        raise HTTPException(status_code=404, detail="One of the runs does not exist (it may have been deleted).")
    return {
        "a": left, "b": right,
        "same_module": left["module"] == right["module"],
        "parameter_diff": diff(left["parameters"], right["parameters"]),
        "result_diff": diff(left["result"], right["result"]),
    }


@router.delete("/runs/{run_id}")
def remove(run_id: int, db: Session = Depends(get_db)):
    if reader.delete_run(db, run_id) == 0:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"removed": 1}


@router.post("/delete-older")
def remove_old(days: int = Query(ge=1, le=3650), db: Session = Depends(get_db)):
    removed = reader.delete_older_than(db, days)
    if removed is None:
        raise HTTPException(status_code=400, detail="The experiments table has no time column, so age cannot be used.")
    return {"removed": removed}