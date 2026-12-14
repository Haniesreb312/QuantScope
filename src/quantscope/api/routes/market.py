"""Historical financial market data endpoints."""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from quantscope.analytics.market_data import get_historical_data
from quantscope.api.config import APISettings, get_api_settings
from quantscope.api.dependencies import validate_market_request
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.schemas.market import (
    DailyPriceResponse,
    HistoricalPricesResponse,
)
from quantscope.api.serialization import frame_to_records

router = APIRouter(
    prefix="/market",
    tags=["Market Data"],
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)


@router.get(
    "/prices",
    response_model=HistoricalPricesResponse,
    summary="Retrieve historical financial prices",
)
def get_prices(
    symbols: Annotated[
        list[str],
        Query(
            description="Requested asset symbols.",
        ),
    ],
    start: Annotated[
        date,
        Query(description="Inclusive historical start date."),
    ],
    end: Annotated[
        date,
        Query(description="Exclusive historical end date."),
    ],
    settings: Annotated[
        APISettings,
        Depends(get_api_settings),
    ],
) -> HistoricalPricesResponse:
    """Retrieve historical OHLCV observations."""
    normalized = validate_market_request(
        symbols,
        start,
        end,
        settings,
    )

    frame = get_historical_data(
        normalized,
        start,
        end,
    )

    frame = frame.copy()

    frame["date"] = frame["date"].dt.date

    observations = [DailyPriceResponse.model_validate(record) for record in frame_to_records(frame)]

    return HistoricalPricesResponse(
        symbols=normalized,
        start=start,
        end=end,
        count=len(observations),
        observations=observations,
    )
