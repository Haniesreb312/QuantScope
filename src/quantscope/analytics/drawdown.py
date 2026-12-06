"""Drawdown and capital loss analysis."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsCalculationError
from quantscope.analytics.validation import (
    FinancialData,
    validate_prices,
)


def calculate_running_peak(
    prices: FinancialData,
) -> FinancialData:
    """Calculate the highest observed price at each observation."""
    validate_prices(prices, min_observations=1)

    return prices.astype("float64").cummax()


def calculate_drawdown(
    prices: FinancialData,
) -> FinancialData:
    """Calculate percentage declines from historical running peaks.

    Drawdowns are decimal values between -1 and 0.
    """
    validate_prices(prices, min_observations=1)

    numeric_prices = prices.astype("float64")
    running_peak = calculate_running_peak(numeric_prices)

    with np.errstate(over="ignore", invalid="ignore"):
        drawdown = numeric_prices / running_peak - 1.0

    if not np.isfinite(drawdown.to_numpy()).all():
        raise AnalyticsCalculationError("Drawdown calculation produced non-finite values.")

    return drawdown


def calculate_max_drawdown(
    prices: FinancialData,
) -> float | pd.Series:
    """Calculate the largest historical peak-to-trough decline."""
    drawdown = calculate_drawdown(prices)

    result = drawdown.min()

    if isinstance(result, pd.Series):
        return result

    return float(result)


def calculate_current_drawdown(
    prices: FinancialData,
) -> float | pd.Series:
    """Calculate drawdown at the most recent observation."""
    drawdown = calculate_drawdown(prices)

    result = drawdown.iloc[-1]

    if isinstance(result, pd.Series):
        return result

    return float(result)


def calculate_drawdown_duration(
    prices: FinancialData,
) -> pd.Series | pd.DataFrame:
    """Calculate consecutive observed periods below a running peak.

    Durations reset to zero whenever the previous peak is recovered.
    Durations represent observations, not calendar days.
    """
    drawdown = calculate_drawdown(prices)

    underwater = drawdown.to_numpy() < 0

    durations = np.zeros(
        underwater.shape,
        dtype=np.int64,
    )

    for position in range(1, len(drawdown)):
        durations[position] = np.where(
            underwater[position],
            durations[position - 1] + 1,
            0,
        )

    if isinstance(prices, pd.Series):
        return pd.Series(
            durations,
            index=prices.index,
            name=prices.name,
        )

    return pd.DataFrame(
        durations,
        index=prices.index,
        columns=prices.columns,
    )


def calculate_max_drawdown_duration(
    prices: FinancialData,
) -> int | pd.Series:
    """Calculate the longest observed period below a historical peak."""
    durations = calculate_drawdown_duration(prices)

    result = durations.max()

    if isinstance(result, pd.Series):
        return result

    return int(result)
