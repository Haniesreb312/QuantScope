"""Application liveness and database readiness endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.exc import SQLAlchemyError

from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.schemas.health import (
    HealthResponse,
    ReadinessResponse,
)
from quantscope.database.connection import (
    check_database_connection,
)
from quantscope.database.exceptions import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
)

router = APIRouter(tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application liveness",
)
def health(
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
) -> HealthResponse:
    """Return application status without requiring PostgreSQL."""
    return HealthResponse(
        service=settings.title,
        version=settings.version,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Database unavailable",
        },
    },
    summary="Database readiness",
)
def readiness(response: Response) -> ReadinessResponse:
    """Check whether PostgreSQL accepts application queries."""
    try:
        connected = check_database_connection()

    except (
        DatabaseConfigurationError,
        DatabaseConnectionError,
        SQLAlchemyError,
    ):
        connected = False

    if not connected:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return ReadinessResponse(
            status="unavailable",
            database="unavailable",
        )

    return ReadinessResponse(
        status="ready",
        database="connected",
    )
