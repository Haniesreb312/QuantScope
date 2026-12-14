"""Asset metadata and historical market data schemas."""

from datetime import date

from pydantic import Field

from quantscope.api.schemas.common import APIModel


class AssetResponse(APIModel):
    """Financial instrument metadata."""

    symbol: str
    name: str
    asset_type: str
    sector: str
    currency: str

    observation_count: int = Field(ge=0)
    first_date: date | None
    last_date: date | None


class AssetListResponse(APIModel):
    """Available financial instruments."""

    count: int = Field(ge=0)
    assets: list[AssetResponse]


class DailyPriceResponse(APIModel):
    """Validated daily financial observation."""

    symbol: str
    date: date

    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    adjusted_close: float = Field(gt=0)

    volume: int = Field(ge=0)

    dividends: float = Field(ge=0)
    stock_splits: float = Field(ge=0)

    currency: str
    source: str


class HistoricalPricesResponse(APIModel):
    """Historical observations for requested financial assets."""

    symbols: list[str]

    start: date
    end: date

    count: int = Field(ge=0)

    historical_research_only: bool = True

    observations: list[DailyPriceResponse]
