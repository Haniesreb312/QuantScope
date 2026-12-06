"""Statistical financial risk measurements."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
)
from quantscope.analytics.performance import (
    DEFAULT_PERIODS_PER_YEAR,
    convert_annual_risk_free_rate,
)
from quantscope.analytics.validation import (
    FinancialData,
    validate_periods_per_year,
    validate_returns,
)

RiskResult = float | pd.Series


def _format_result(
    result: float | pd.Series,
) -> RiskResult:
    """Return a finite scalar or a finite per-asset result."""
    if not np.isfinite(result).all():
        raise AnalyticsCalculationError("Risk calculation produced non-finite values.")

    if isinstance(result, pd.Series):
        return result

    return float(result)


def calculate_volatility(
    returns: FinancialData,
) -> RiskResult:
    """Calculate sample standard deviation of periodic returns."""
    validate_returns(returns, min_observations=2)

    numeric_returns = returns.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        volatility = numeric_returns.std(ddof=1)

    return _format_result(volatility)


def calculate_annualized_volatility(
    returns: FinancialData,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> RiskResult:
    """Annualize periodic return volatility."""
    validate_periods_per_year(periods_per_year)

    volatility = calculate_volatility(returns)

    with np.errstate(over="ignore", invalid="ignore"):
        annualized = volatility * np.sqrt(periods_per_year)

    return _format_result(annualized)


def calculate_downside_deviation(
    returns: FinancialData,
    annual_target_return: float = 0.0,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> RiskResult:
    """Calculate periodic downside deviation relative to a target."""
    validate_returns(returns, min_observations=2)

    periodic_target = convert_annual_risk_free_rate(
        annual_target_return,
        periods_per_year,
    )

    deviations = (returns.astype("float64") - periodic_target).clip(upper=0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sqrt(deviations.pow(2).mean())

    return _format_result(result)


def calculate_annualized_downside_deviation(
    returns: FinancialData,
    annual_target_return: float = 0.0,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> RiskResult:
    """Annualize downside deviation using square-root scaling."""
    downside = calculate_downside_deviation(
        returns=returns,
        annual_target_return=annual_target_return,
        periods_per_year=periods_per_year,
    )

    with np.errstate(over="ignore", invalid="ignore"):
        annualized = downside * np.sqrt(periods_per_year)

    return _format_result(annualized)
