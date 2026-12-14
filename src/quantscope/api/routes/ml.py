"""Historical financial machine learning endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.schemas.importance import (
    ImportanceRequest,
    ImportanceResponse,
)
from quantscope.api.schemas.ml import (
    ForecastRequest,
    ForecastResponse,
)
from quantscope.api.schemas.research import (
    ResearchRequest,
    ResearchResponse,
)
from quantscope.api.services.importance import execute_importance
from quantscope.api.services.ml import execute_forecast
from quantscope.api.services.research import execute_research

router = APIRouter(
    prefix="/ml",
    tags=["Machine Learning"],
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)


@router.post(
    "/forecast",
    response_model=ForecastResponse,
    summary="Forecast volatility from the latest historical observation",
)
def forecast(
    request: ForecastRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
) -> ForecastResponse:
    """Generate an annualized historical-origin volatility forecast."""

    return execute_forecast(request, settings)


@router.post(
    "/research",
    response_model=ResearchResponse,
    summary="Evaluate historical volatility forecasting models",
)
def research(
    request: ResearchRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
) -> ResearchResponse:
    """Select forecasting strategies and evaluate reserved-period results."""

    return execute_research(request, settings)


@router.post(
    "/importance",
    response_model=ImportanceResponse,
    summary="Interpret historical volatility forecasting models",
)
def importance(
    request: ImportanceRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
) -> ImportanceResponse:
    """Calculate native and validation-period permutation importance."""

    return execute_importance(request, settings)
