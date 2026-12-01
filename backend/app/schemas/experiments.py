from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class ExperimentItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    module: str
    name: str
    duration_ms: Optional[float] = None
    created_at: datetime


class ExperimentSummary(BaseModel):
    total: int
    by_module: dict[str, int]
    recent: list[ExperimentItem]