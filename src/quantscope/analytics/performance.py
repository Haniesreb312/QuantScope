"""Annualized and risk-adjusted financial performance calculations."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
)
from quantscope.analytics.validation import (
    FinancialData,
    validate_periods_per_year,
    validate_returns,
)

DEFAULT_PERIODS_PER_YEAR = 252

PerformanceResult = float | pd.Series


def _format_result(
    result: float | pd.Series,
) -> PerformanceResult:
    """Return a finite scalar or a finite per-asset result."""
    if not np.isfinite(result).all():
        raise AnalyticsCalculationError("Performance calculation produced non-finite values.")

    if isinstance(result, pd.Series):
        return result

    return float(result)


def calculate_annualized_return(
    returns: FinancialData,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> PerformanceResult:
    """Calculate annualized geometric investment growth."""
    validate_returns(returns)
    validate_periods_per_year(periods_per_year)

    numeric_returns = returns.astype("float64")

    mean_log_return = np.log1p(numeric_returns).mean()

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.expm1(mean_log_return * periods_per_year)

    return _format_result(result)


def calculate_annualized_arithmetic_return(
    returns: FinancialData,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> PerformanceResult:
    """Annualize the arithmetic mean of periodic simple returns."""
    validate_returns(returns)
    validate_periods_per_year(periods_per_year)

    numeric_returns = returns.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        result = numeric_returns.mean() * periods_per_year

    return _format_result(result)


def convert_annual_risk_free_rate(
    annual_risk_free_rate: float,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """Convert an effective annual risk-free rate to a periodic rate."""
    validate_periods_per_year(periods_per_year)

    if (
        isinstance(annual_risk_free_rate, bool)
        or not isinstance(
            annual_risk_free_rate,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(annual_risk_free_rate)
        or annual_risk_free_rate <= -1
    ):
        raise AnalyticsValidationError(
            "Annual risk-free rate must be finite and greater than -100%."
        )

    return float(np.expm1(np.log1p(float(annual_risk_free_rate)) / periods_per_year))


def calculate_sharpe_ratio(
    returns: FinancialData,
    annual_risk_free_rate: float = 0.0,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> PerformanceResult:
    """Calculate annualized Sharpe ratios using sample volatility."""
    validate_returns(returns, min_observations=2)

    periodic_rate = convert_annual_risk_free_rate(
        annual_risk_free_rate,
        periods_per_year,
    )

    excess_returns = returns.astype("float64") - periodic_rate

    mean_excess = excess_returns.mean()
    standard_deviation = excess_returns.std(ddof=1)

    if np.asarray(standard_deviation == 0).any():
        raise AnalyticsCalculationError("Sharpe ratio is undefined for zero-volatility returns.")

    with np.errstate(
        divide="ignore",
        over="ignore",
        invalid="ignore",
    ):
        result = (mean_excess / standard_deviation) * np.sqrt(periods_per_year)

    return _format_result(result)


def calculate_sortino_ratio(
    returns: FinancialData,
    annual_risk_free_rate: float = 0.0,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> PerformanceResult:
    """Calculate annualized Sortino ratios using downside deviation."""
    validate_returns(returns, min_observations=2)

    periodic_rate = convert_annual_risk_free_rate(
        annual_risk_free_rate,
        periods_per_year,
    )

    excess_returns = returns.astype("float64") - periodic_rate

    downside_returns = excess_returns.clip(upper=0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        downside_deviation = np.sqrt(downside_returns.pow(2).mean())

    if np.asarray(downside_deviation == 0).any():
        raise AnalyticsCalculationError("Sortino ratio is undefined without downside deviation.")

    with np.errstate(
        divide="ignore",
        over="ignore",
        invalid="ignore",
    ):
        result = (excess_returns.mean() / downside_deviation) * np.sqrt(periods_per_year)

    return _format_result(result)
