"""Historical portfolio backtesting endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.schemas.backtesting import (
    BacktestRequest,
    BacktestResponse,
)
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.services.backtesting import execute_backtest

router = APIRouter(
    prefix="/backtesting",
    tags=["Historical Backtesting"],
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)


@router.post(
    "",
    response_model=BacktestResponse,
    summary="Evaluate a chronological historical portfolio strategy",
)
def backtest(
    request: BacktestRequest,
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
) -> BacktestResponse:
    """Evaluate historical performance, trading costs and benchmarks."""

    return execute_backtest(
        request,
        settings,
    )
