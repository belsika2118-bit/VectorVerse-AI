"""Reads the experiments table with the columns it really has."""

import json
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import MetaData, Table, delete, func, select
from sqlalchemy.orm import Session

from app.services.history_core import numeric_metrics

TIME_COLUMNS = ("created_at", "timestamp", "created", "started_at")


def _table(db: Session) -> Table:
    return Table("experiments", MetaData(), autoload_with=db.get_bind())


def time_column(table: Table):
    for name in TIME_COLUMNS:
        if name in table.c:
            return table.c[name]
    return None


def _clean(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _row(table: Table, row) -> dict[str, Any]:
    m = row._mapping
    tcol = time_column(table)
    result = _json(m["result"]) if "result" in table.c else None
    return {
        "id": m["id"],
        "module": m["module"],
        "name": m["name"],
        "duration_ms": _clean(m["duration_ms"]),
        "created_at": _clean(m[tcol.name]) if tcol is not None else None,
        "parameters": _json(m["parameters"]) if "parameters" in table.c else None,
        "result": result,
        "metrics": numeric_metrics(result),
    }


def capabilities(db: Session) -> dict[str, bool]:
    t = _table(db)
    return {"has_time": time_column(t) is not None, "has_parameters": "parameters" in t.c,
            "has_result": "result" in t.c}


def list_modules(db: Session) -> list[dict[str, Any]]:
    t = _table(db)
    rows = db.execute(select(t.c.module, func.count()).group_by(t.c.module).order_by(t.c.module))
    return [{"module": mod, "count": count} for mod, count in rows]


def list_runs(db: Session, module: Optional[str], limit: int, offset: int):
    t = _table(db)
    base = select(t)
    count = select(func.count()).select_from(t)
    if module:
        base, count = base.where(t.c.module == module), count.where(t.c.module == module)
    rows = db.execute(base.order_by(t.c.id.desc()).limit(limit).offset(offset)).all()
    return [_row(t, r) for r in rows], int(db.scalar(count) or 0)


def get_run(db: Session, run_id: int) -> Optional[dict[str, Any]]:
    t = _table(db)
    row = db.execute(select(t).where(t.c.id == run_id)).first()
    return _row(t, row) if row else None


def delete_run(db: Session, run_id: int) -> int:
    t = _table(db)
    count = db.execute(delete(t).where(t.c.id == run_id)).rowcount
    db.commit()
    return count


def delete_older_than(db: Session, days: int) -> Optional[int]:
    """Returns None when the table has no time column (nothing is deleted)."""
    t = _table(db)
    tcol = time_column(t)
    if tcol is None:
        return None
    count = db.execute(delete(t).where(tcol < func.now() - timedelta(days=days))).rowcount
    db.commit()
    return count