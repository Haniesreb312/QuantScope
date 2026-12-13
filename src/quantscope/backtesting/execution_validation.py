"""Shared validation of historical execution results."""

import numpy as np
import pandas as pd

from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import HistoricalExecutionResult
from quantscope.backtesting.validation import validate_historical_index


def validate_execution_result(
    execution: object,
) -> HistoricalExecutionResult:
    """Validate the historical execution input."""
    if not isinstance(execution, HistoricalExecutionResult):
        raise BacktestValidationError("execution must be a HistoricalExecutionResult.")

    if not isinstance(execution.wealth, pd.Series):
        raise BacktestValidationError("Historical wealth must be a pandas Series.")

    validate_historical_index(execution.wealth.index)

    if not isinstance(execution.net_returns, pd.Series):
        raise BacktestValidationError("Historical net returns must be a pandas Series.")

    if not execution.net_returns.index.equals(execution.wealth.index[1:]):
        raise BacktestValidationError("Portfolio returns do not align with portfolio wealth.")

    try:
        wealth = execution.wealth.to_numpy(dtype=np.float64)
        returns = execution.net_returns.to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BacktestValidationError(
            "Portfolio performance cannot be represented as float64."
        ) from exc

    if not np.isfinite(wealth).all() or (wealth <= 0.0).any():
        raise BacktestValidationError("Historical portfolio wealth must be finite and positive.")

    if not np.isfinite(returns).all() or (returns <= -1.0).any():
        raise BacktestValidationError(
            "Historical portfolio returns must be finite and above -100%."
        )

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            reconstructed = wealth[1:] / wealth[:-1] - 1.0
    except FloatingPointError as exc:
        raise BacktestCalculationError(
            "Portfolio return reconstruction exceeded numerical limits."
        ) from exc

    if not np.allclose(
        returns,
        reconstructed,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise BacktestValidationError("Portfolio returns are inconsistent with portfolio wealth.")

    return execution
