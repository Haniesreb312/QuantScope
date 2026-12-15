"""HTTP contracts for volatility model interpretation."""

from datetime import date
from typing import Literal

from pydantic import Field

from quantscope.api.schemas.common import APIModel


class ImportanceRequest(APIModel):
    """Bounded historical model interpretation request."""

    symbol: str

    start: date
    end: date

    model: Literal[
        "ridge",
        "random_forest",
        "gradient_boosting",
    ] = "ridge"

    forecast_horizon: Literal[5, 21, 63] = 21

    training_window: int = Field(
        default=504,
        strict=True,
        ge=126,
        le=1008,
    )

    repeats: int = Field(
        default=3,
        strict=True,
        ge=1,
        le=5,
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


class NativeImportanceResponse(APIModel):
    """Native model-specific feature importance."""

    feature: str
    value: float
    absolute_importance: float

    method: Literal[
        "standardized_coefficient",
        "impurity_importance",
    ]


class PermutationImportanceResponse(APIModel):
    """Validation-period forecast degradation."""

    feature: str

    importance_mean: float
    importance_std: float

    original_rmse: float
    repeats: int


class ImportanceResponse(APIModel):
    """Historical feature interpretation results."""

    configuration: ImportanceRequest

    symbol: str
    model: str

    feature_count: int

    training_start: date
    training_end: date
    training_target_end: date
    training_samples: int

    validation_start: date
    validation_end: date
    validation_samples: int

    native_importance_available: bool

    native_importance: list[NativeImportanceResponse] | None

    permutation_importance: list[PermutationImportanceResponse]

    original_validation_rmse: float

    evaluation_partition: Literal["validation"] = "validation"

    training_policy: Literal["fixed_before_validation"] = "fixed_before_validation"

    historical_research_only: bool = True
    causal_interpretation: bool = False
    reserved_test_used: bool = False
