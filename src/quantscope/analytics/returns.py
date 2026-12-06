"""Financial return calculations for the QuantScope analytics engine."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
)
from quantscope.analytics.validation import (
    FinancialData,
    validate_prices,
    validate_returns,
)


def calculate_simple_returns(
    prices: FinancialData,
) -> FinancialData:
    """Calculate percentage price changes between consecutive observations.

    Returns are expressed as decimal values rather than percentages.
    The initial observation is excluded because no preceding price exists.
    """
    validate_prices(prices, min_observations=2)

    numeric_prices = prices.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        returns = numeric_prices.pct_change(fill_method=None).iloc[1:]

    if not np.isfinite(returns.to_numpy()).all():
        raise AnalyticsCalculationError("Simple return calculation produced non-finite values.")

    validate_returns(returns)

    return returns


def calculate_log_returns(
    prices: FinancialData,
) -> FinancialData:
    """Calculate continuously compounded financial returns."""
    validate_prices(prices, min_observations=2)

    numeric_prices = prices.astype("float64")

    log_returns = np.log(numeric_prices).diff().iloc[1:]

    if not np.isfinite(log_returns.to_numpy()).all():
        raise AnalyticsCalculationError("Log return calculation produced non-finite values.")

    return log_returns


def calculate_cumulative_returns(
    returns: FinancialData,
) -> FinancialData:
    """Calculate compounded cumulative returns from simple returns."""
    validate_returns(returns)

    numeric_returns = returns.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        cumulative = (1.0 + numeric_returns).cumprod() - 1.0

    if not np.isfinite(cumulative.to_numpy()).all():
        raise AnalyticsCalculationError("Cumulative return calculation produced non-finite values.")

    return cumulative


def calculate_total_return(
    prices: FinancialData,
) -> float | pd.Series:
    """Calculate the total return between the first and last prices."""
    validate_prices(prices, min_observations=2)

    numeric_prices = prices.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        total_return = numeric_prices.iloc[-1] / numeric_prices.iloc[0] - 1.0

    if not np.isfinite(total_return).all():
        raise AnalyticsCalculationError("Total return calculation produced non-finite values.")

    if isinstance(prices, pd.Series):
        return float(total_return)

    return total_return


def calculate_wealth_index(
    prices: FinancialData,
    initial_value: float = 100.0,
) -> FinancialData:
    """Calculate historical growth of an initial investment.

    The first observation equals the initial investment value.
    Each subsequent value represents compounded investment growth.
    """
    validate_prices(prices, min_observations=2)

    if (
        isinstance(initial_value, bool)
        or not isinstance(
            initial_value,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(initial_value)
        or initial_value <= 0
    ):
        raise AnalyticsValidationError("Initial investment value must be finite and positive.")

    numeric_prices = prices.astype("float64")

    with np.errstate(over="ignore", invalid="ignore"):
        wealth = (numeric_prices / numeric_prices.iloc[0]) * float(initial_value)

    if not np.isfinite(wealth.to_numpy()).all():
        raise AnalyticsCalculationError("Wealth index calculation produced non-finite values.")

    return wealth
