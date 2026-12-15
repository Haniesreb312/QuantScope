"""Historical financial analytics endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from quantscope.api.concurrency import CalculationLimiter
from quantscope.api.config import (
    APISettings,
    get_api_settings,
)
from quantscope.api.dependencies import get_calculation_limiter
from quantscope.api.schemas.analytics import (
    AnalyticsRequest,
    AnalyticsResponse,
)
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.services.analytics import execute_analytics

router = APIRouter(
    prefix="/analytics",
    tags=["Financial Analytics"],
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)


@router.post(
    "",
    response_model=AnalyticsResponse,
    summary="Calculate historical financial analytics",
)
def get_analytics(
    request: AnalyticsRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
    limiter: Annotated[
        CalculationLimiter,
        Depends(get_calculation_limiter),
    ],
) -> AnalyticsResponse:
    """Calculate historical performance, risk and dependence metrics.

    Returns financial summary statistics and chart-ready matrices
    using historical market observations.
    """
    return limiter.run(execute_analytics, request, settings)
