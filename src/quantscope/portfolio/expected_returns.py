"""Expected return estimation for portfolio optimization."""

from typing import Literal

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.performance import DEFAULT_PERIODS_PER_YEAR
from quantscope.analytics.validation import validate_periods_per_year
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioValidationError,
)
from quantscope.portfolio.validation import (
    validate_assets,
    validate_portfolio_returns,
    validate_real_number,
    validate_weights,
)

ExpectedReturnMethod = Literal["historical_mean", "exponential"]


def estimate_expected_returns(
    returns: pd.DataFrame,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    method: ExpectedReturnMethod = "historical_mean",
    span: int = 60,
) -> pd.Series:
    """Estimate annualized arithmetic expected asset returns."""
    validated = validate_portfolio_returns(returns)

    try:
        validate_periods_per_year(periods_per_year)
    except AnalyticsError as exc:
        raise PortfolioValidationError(str(exc)) from exc

    if method not in ("historical_mean", "exponential"):
        raise PortfolioValidationError("Unsupported expected return estimation method.")

    with np.errstate(over="ignore", invalid="ignore"):
        if method == "historical_mean":
            estimates = validated.mean() * periods_per_year

        else:
            if isinstance(span, bool) or not isinstance(span, int) or span < 2:
                raise PortfolioValidationError(
                    "Exponential span must be an integer of at least two."
                )

            estimates = (
                validated.ewm(
                    span=span,
                    adjust=True,
                    min_periods=2,
                )
                .mean()
                .iloc[-1]
                * periods_per_year
            )

    if not np.isfinite(estimates.to_numpy()).all():
        raise PortfolioCalculationError("Expected return estimation produced non-finite values.")

    estimates.index.name = "symbol"
    estimates.name = "expected_return"

    return estimates


def validate_expected_returns(
    expected_returns: pd.Series,
) -> pd.Series:
    """Validate a labeled vector of annualized expected returns."""
    if not isinstance(expected_returns, pd.Series):
        raise PortfolioValidationError("Expected returns must be a pandas Series.")

    if isinstance(expected_returns.index, pd.MultiIndex):
        raise PortfolioValidationError("Expected returns require a single-level asset index.")

    validate_assets(expected_returns.index.tolist())

    if (
        not pd.api.types.is_numeric_dtype(expected_returns.dtype)
        or pd.api.types.is_bool_dtype(expected_returns.dtype)
        or pd.api.types.is_complex_dtype(expected_returns.dtype)
    ):
        raise PortfolioValidationError("Expected returns must contain real numeric values.")

    if expected_returns.isna().any():
        raise PortfolioValidationError("Expected returns cannot contain missing values.")

    validated = expected_returns.astype("float64").copy()

    if not np.isfinite(validated.to_numpy()).all():
        raise PortfolioValidationError("Expected returns must be finite.")

    validated.index.name = "symbol"
    validated.name = "expected_return"

    return validated


def calculate_expected_portfolio_return(
    weights: pd.Series,
    expected_returns: pd.Series,
) -> float:
    """Calculate annualized expected portfolio return."""
    estimates = validate_expected_returns(expected_returns)

    aligned_weights = validate_weights(
        weights,
        assets=estimates.index.tolist(),
    )

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(aligned_weights.to_numpy() @ estimates.to_numpy())

    if not np.isfinite(result):
        raise PortfolioCalculationError("Expected portfolio return is not finite.")

    return result


def calculate_expected_excess_return(
    weights: pd.Series,
    expected_returns: pd.Series,
    annual_risk_free_rate: float = 0.0,
) -> float:
    """Calculate expected annual return above the risk-free rate."""
    risk_free_rate = validate_real_number(
        annual_risk_free_rate,
        "Annual risk-free rate",
    )

    if risk_free_rate <= -1.0:
        raise PortfolioValidationError("Annual risk-free rate must be greater than negative one.")

    expected_return = calculate_expected_portfolio_return(
        weights,
        expected_returns,
    )

    result = expected_return - risk_free_rate

    if not np.isfinite(result):
        raise PortfolioCalculationError("Expected excess return is not finite.")

    return result
