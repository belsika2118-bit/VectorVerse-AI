from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Shape of the JSON returned by GET /api/health."""

    status: str
    app_name: str
    version: str
    environment: str
    python_version: str
    database: str
    server_time: datetime