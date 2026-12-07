"""Input validation for portfolio construction and optimization."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.validation import validate_returns
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)

WEIGHT_TOLERANCE = 1e-10


def validate_assets(assets: Sequence[str]) -> list[str]:
    """Validate unique, nonempty financial asset labels."""
    if isinstance(assets, (str, bytes)) or not isinstance(assets, Sequence):
        raise PortfolioValidationError("Assets must be provided as a sequence.")

    if len(assets) == 0:
        raise PortfolioValidationError("At least one asset is required.")

    validated = []

    for asset in assets:
        if not isinstance(asset, str) or not asset.strip():
            raise PortfolioValidationError("Asset labels must be nonempty strings.")

        if asset != asset.strip():
            raise PortfolioValidationError("Asset labels cannot contain surrounding whitespace.")

        validated.append(asset)

    if len(set(validated)) != len(validated):
        raise PortfolioValidationError("Duplicate asset labels are not allowed.")

    return validated


def validate_real_number(value: float, name: str) -> float:
    """Validate a finite real-valued scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise PortfolioValidationError(f"{name} must be a real number.")

    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise PortfolioValidationError(f"{name} cannot be represented as a finite float.") from exc

    if not np.isfinite(result):
        raise PortfolioValidationError(f"{name} must be finite.")

    return result


def validate_weights(
    weights: pd.Series,
    assets: Sequence[str] | None = None,
) -> pd.Series:
    """Validate and align fully invested long-only portfolio weights."""
    if not isinstance(weights, pd.Series):
        raise PortfolioValidationError("Portfolio weights must be a pandas Series.")

    if isinstance(weights.index, pd.MultiIndex):
        raise PortfolioValidationError("Portfolio weights require a single-level asset index.")

    weight_assets = validate_assets(weights.index.tolist())

    if (
        not pd.api.types.is_numeric_dtype(weights.dtype)
        or pd.api.types.is_bool_dtype(weights.dtype)
        or pd.api.types.is_complex_dtype(weights.dtype)
    ):
        raise PortfolioValidationError("Portfolio weights must contain real numeric values.")

    if weights.isna().any():
        raise PortfolioValidationError("Portfolio weights cannot contain missing values.")

    validated = weights.astype("float64").copy()

    if not np.isfinite(validated.to_numpy()).all():
        raise PortfolioValidationError("Portfolio weights must be finite.")

    if (validated < 0.0).any():
        raise PortfolioConstraintError(
            "Negative weights are not permitted in long-only portfolios."
        )

    if (validated > 1.0).any():
        raise PortfolioConstraintError("Individual portfolio weights cannot exceed one.")

    if not np.isclose(
        validated.sum(),
        1.0,
        atol=WEIGHT_TOLERANCE,
        rtol=0.0,
    ):
        raise PortfolioConstraintError("Portfolio weights must sum to one.")

    if assets is not None:
        requested = validate_assets(assets)

        if set(weight_assets) != set(requested):
            raise PortfolioValidationError(
                "Portfolio weight labels must match the requested assets."
            )

        validated = validated.reindex(requested)

    validated.index.name = "symbol"
    validated.name = "weight"

    return validated


def validate_portfolio_returns(
    returns: pd.DataFrame,
    min_observations: int = 2,
) -> pd.DataFrame:
    """Validate an aligned matrix of historical asset returns."""
    if not isinstance(returns, pd.DataFrame):
        raise PortfolioValidationError("Asset returns must be a pandas DataFrame.")

    if isinstance(returns.index, pd.MultiIndex):
        raise PortfolioValidationError("Return observations require a single-level index.")

    validate_assets(returns.columns.tolist())

    try:
        validate_returns(
            returns,
            min_observations=min_observations,
        )
    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    return returns.astype("float64").copy()
