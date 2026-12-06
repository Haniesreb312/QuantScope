"""Historical and parametric financial tail risk measurements."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantscope.analytics.exceptions import AnalyticsCalculationError
from quantscope.analytics.validation import (
    FinancialData,
    validate_confidence_level,
    validate_returns,
)

TailRiskResult = float | pd.Series


def _format_result(
    result: float | np.ndarray,
    returns: FinancialData,
) -> TailRiskResult:
    """Return finite risk results with appropriate asset labels."""
    if not np.isfinite(result).all():
        raise AnalyticsCalculationError("Tail risk calculation produced non-finite values.")

    if isinstance(returns, pd.Series):
        return float(result)

    return pd.Series(
        result,
        index=returns.columns,
        dtype="float64",
    )


def calculate_historical_var(
    returns: FinancialData,
    confidence_level: float = 0.95,
) -> TailRiskResult:
    """Calculate historical Value at Risk from empirical losses.

    Losses are defined as negative simple returns.
    The empirical inverse CDF determines the loss quantile.
    """
    validate_returns(returns, min_observations=2)
    validate_confidence_level(confidence_level)

    losses = -returns.to_numpy(dtype=np.float64)

    result = np.quantile(
        losses,
        confidence_level,
        axis=0,
        method="inverted_cdf",
    )

    return _format_result(result, returns)


def calculate_parametric_var(
    returns: FinancialData,
    confidence_level: float = 0.95,
) -> TailRiskResult:
    """Calculate Gaussian Value at Risk using sample volatility."""
    validate_returns(returns, min_observations=2)
    validate_confidence_level(confidence_level)

    values = returns.to_numpy(dtype=np.float64)

    mean_return = np.mean(values, axis=0)
    volatility = np.std(values, axis=0, ddof=1)

    quantile = norm.ppf(confidence_level)

    result = -mean_return + volatility * quantile

    return _format_result(result, returns)


def calculate_expected_shortfall(
    returns: FinancialData,
    confidence_level: float = 0.95,
) -> TailRiskResult:
    """Calculate empirical Expected Shortfall.

    Fractional weighting includes exactly the requested tail probability,
    even when the tail contains a non-integer number of observations.
    """
    validate_returns(returns, min_observations=2)
    validate_confidence_level(confidence_level)

    losses = -returns.to_numpy(dtype=np.float64)

    sorted_losses = np.sort(
        losses,
        axis=0,
    )[::-1]

    tail_size = len(returns) * (1.0 - confidence_level)

    weights = np.clip(
        tail_size - np.arange(len(returns)),
        0.0,
        1.0,
    )

    if sorted_losses.ndim == 2:
        weights = weights[:, np.newaxis]

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sum(
            sorted_losses * (weights / tail_size),
            axis=0,
        )

    return _format_result(result, returns)


def calculate_parametric_expected_shortfall(
    returns: FinancialData,
    confidence_level: float = 0.95,
) -> TailRiskResult:
    """Calculate Expected Shortfall under a normal return model."""
    validate_returns(returns, min_observations=2)
    validate_confidence_level(confidence_level)

    values = returns.to_numpy(dtype=np.float64)

    mean_return = np.mean(values, axis=0)
    volatility = np.std(values, axis=0, ddof=1)

    quantile = norm.ppf(confidence_level)

    tail_factor = norm.pdf(quantile) / (1.0 - confidence_level)

    result = -mean_return + volatility * tail_factor

    return _format_result(result, returns)
