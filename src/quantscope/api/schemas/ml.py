"""HTTP contracts for financial volatility forecasting."""

from datetime import date
from typing import Annotated, Literal

from pydantic import Field, field_validator

from quantscope.api.schemas.common import APIModel

ForecastModel = Literal[
    "historical_volatility",
    "historical_mean",
    "ewma",
    "ridge",
    "random_forest",
    "gradient_boosting",
]

FeatureWindow = Annotated[
    int,
    Field(strict=True, ge=2, le=252),
]


class ForecastRequest(APIModel):
    """Parameters for latest historical volatility forecasting."""

    symbol: str

    start: date
    end: date

    model: ForecastModel = "ewma"

    forecast_horizon: int = Field(
        default=21,
        strict=True,
        ge=1,
        le=252,
    )

    periods_per_year: int = Field(
        default=252,
        strict=True,
        ge=1,
        le=365,
    )

    feature_windows: list[FeatureWindow] = Field(
        default_factory=lambda: [5, 10, 21, 63],
        min_length=1,
        max_length=10,
    )

    training_window: int | None = Field(
        default=504,
        strict=True,
        ge=126,
        le=5000,
    )

    ewma_decay: float = Field(
        default=0.94,
        strict=True,
        gt=0.0,
        lt=1.0,
    )

    random_seed: int = Field(
        default=42,
        strict=True,
        ge=0,
        le=2**32 - 1,
    )

    price_field: Literal[
        "close",
        "adjusted_close",
    ] = "adjusted_close"

    @field_validator("feature_windows")
    @classmethod
    def validate_feature_windows(
        cls,
        values: list[int],
    ) -> list[int]:
        """Require unique and strictly increasing feature windows."""

        if values != sorted(set(values)):
            raise ValueError("Feature windows must be unique and strictly increasing.")

        return values


class ForecastResponse(APIModel):
    """Latest historical volatility forecast and training metadata."""

    symbol: str
    model: ForecastModel

    is_machine_learning: bool

    forecast_origin: date
    forecast_horizon: int
    periods_per_year: int

    forecast_volatility: float = Field(ge=0.0)
    forecast_percentage: float = Field(ge=0.0)

    price_field: str

    historical_start: date
    historical_end: date
    historical_observations: int

    training_start: date
    training_end: date
    training_target_end: date

    training_samples: int
    training_window: int | None

    baseline_forecasts: dict[str, float]

    historical_research_only: bool = True
    live_forecast: bool = False

    configuration: ForecastRequest
