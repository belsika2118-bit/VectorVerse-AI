import platform
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.database.session import check_database_connection
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Report API status and the REAL PostgreSQL connection status."""
    db_ok = check_database_connection()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        python_version=platform.python_version(),
        database="connected" if db_ok else "unavailable",
        server_time=datetime.now(timezone.utc),
    )