"""Monte Carlo portfolio simulation endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from quantscope.api.concurrency import CalculationLimiter
from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.dependencies import get_calculation_limiter
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.schemas.simulation import (
    SimulationRequest,
    SimulationResponse,
)
from quantscope.api.services.simulation import execute_simulation

router = APIRouter(
    prefix="/simulation",
    tags=["Monte Carlo Simulation"],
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
    response_model=SimulationResponse,
    summary="Execute a historical Monte Carlo portfolio simulation",
)
def run_simulation(
    request: SimulationRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
    limiter: Annotated[
        CalculationLimiter,
        Depends(get_calculation_limiter),
    ],
) -> SimulationResponse:
    """Simulate hypothetical wealth distributions and financial risk."""

    return limiter.run(execute_simulation, request, settings)
