"""Portfolio construction and optimization endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from quantscope.api.concurrency import CalculationLimiter
from quantscope.api.config import (
    APISettings,
    get_api_settings,
)
from quantscope.api.dependencies import get_calculation_limiter
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.schemas.portfolio import (
    PortfolioRequest,
    PortfolioResponse,
)
from quantscope.api.services.portfolio import execute_portfolio

router = APIRouter(
    prefix="/portfolio",
    tags=["Portfolio Optimization"],
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)


@router.post(
    "/optimize",
    response_model=PortfolioResponse,
    summary="Construct and optimize a historical portfolio",
)
def optimize_portfolio(
    request: PortfolioRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
    limiter: Annotated[
        CalculationLimiter,
        Depends(get_calculation_limiter),
    ],
) -> PortfolioResponse:
    """Analyze allocations, estimated returns, risk and efficient frontiers."""

    return limiter.run(execute_portfolio, request, settings)
