"""Financial asset discovery endpoints."""

from fastapi import APIRouter

from quantscope.api.dependencies import validate_symbol
from quantscope.api.errors import APIError
from quantscope.api.schemas.common import ErrorResponse
from quantscope.api.schemas.market import (
    AssetListResponse,
    AssetResponse,
)
from quantscope.api.services.market import list_assets

router = APIRouter(
    prefix="/assets",
    tags=["Assets"],
    responses={
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)


@router.get(
    "",
    response_model=AssetListResponse,
    summary="List available financial assets",
)
def get_assets() -> AssetListResponse:
    """Return available assets and their historical data coverage."""
    assets = list_assets()

    return AssetListResponse(
        count=len(assets),
        assets=assets,
    )


@router.get(
    "/{symbol}",
    response_model=AssetResponse,
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Retrieve financial asset metadata",
)
def get_asset(symbol: str) -> AssetResponse:
    """Return metadata for a single financial instrument."""
    normalized = validate_symbol(symbol)

    assets = list_assets(normalized)

    if not assets:
        raise APIError(
            404,
            "not_found",
            "Requested financial asset was not found.",
        )

    return assets[0]
