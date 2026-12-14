"""HTTP contracts for historical volatility forecasting research."""

from datetime import date
from typing import Literal

from pydantic import Field

from quantscope.api.schemas.analytics import FinancialMatrix
from quantscope.api.schemas.common import APIModel
from quantscope.api.schemas.ml import ForecastModel

TrainingPolicy = Literal[
    "fixed",
    "expanding",
    "rolling",
]


class ResearchRequest(APIModel):
    """Bounded historical forecasting experiment."""

    symbol: str

    start: date
    end: date

    forecast_horizon: Literal[5, 21, 63] = 21

    price_field: Literal[
        "close",
        "adjusted_close",
    ] = "adjusted_close"

    retrain_interval: int = Field(
        default=21,
        strict=True,
        ge=21,
        le=126,
    )

    rolling_train_samples: int = Field(
        default=504,
        strict=True,
        ge=126,
        le=1008,
    )


class ResearchSummary(APIModel):
    """Validation selection and reserved-period results."""

    selected_model: ForecastModel
    selected_policy: TrainingPolicy

    validation_rmse: float = Field(ge=0.0)

    candidate_count: int = Field(ge=1)

    baseline_model: ForecastModel
    baseline_policy: TrainingPolicy

    test_start: date
    test_end: date

    test_observations: int = Field(ge=1)

    test_rmse: float = Field(ge=0.0)
    baseline_test_rmse: float = Field(ge=0.0)

    relative_test_improvement: float | None

    forecast_horizon: int


class ResearchResponse(APIModel):
    """Historical forecasting research results."""

    configuration: ResearchRequest

    summary: ResearchSummary

    validation_candidates: list[dict]

    test_metrics: list[dict]

    test_actual: FinancialMatrix
    test_forecasts: FinancialMatrix

    test_training_history: list[dict]

    historical_research_only: bool = True

    chronological_evaluation: bool = True

    selection_metric: str = "rmse"

    live_forecast: bool = False
