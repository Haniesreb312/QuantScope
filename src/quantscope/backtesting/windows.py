"""Chronological estimation windows for historical backtesting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import BacktestWindowError
from quantscope.backtesting.validation import (
    validate_backtest_config,
    validate_historical_index,
)


@dataclass(frozen=True, slots=True)
class EstimationWindow:
    """Historical information available at one portfolio decision.

    All positions refer to the original historical price matrix.
    Training start and end positions are inclusive.
    """

    training_start_position: int
    training_end_position: int
    signal_position: int
    execution_position: int

    training_start_date: pd.Timestamp
    training_end_date: pd.Timestamp
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp

    @property
    def training_price_count(self) -> int:
        """Return the number of training price observations."""
        return self.training_end_position - self.training_start_position + 1

    @property
    def training_return_count(self) -> int:
        """Return the number of historical training returns."""
        return self.training_price_count - 1

    @property
    def first_evaluation_position(self) -> int:
        """Return the ending position of the first evaluated return."""
        return self.execution_position + 1

    @property
    def price_slice(self) -> slice:
        """Return the inclusive historical training price slice."""
        return slice(
            self.training_start_position,
            self.training_end_position + 1,
        )

    @property
    def return_slice(self) -> slice:
        """Return a slice for a price-aligned return matrix.

        The return matrix must omit the first price observation.
        """
        return slice(
            self.training_start_position,
            self.training_end_position,
        )


def _validate_position(
    position: object,
    observation_count: int,
) -> int:
    """Validate a historical observation position."""
    if isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
        raise BacktestWindowError("Historical observation positions must be integers.")

    result = int(position)

    if not 0 <= result < observation_count:
        raise BacktestWindowError("Historical observation position is out of bounds.")

    return result


def first_signal_position(config: BacktestConfig) -> int:
    """Return the earliest signal with sufficient training returns."""
    config = validate_backtest_config(config)

    return config.min_training_observations


def first_execution_position(config: BacktestConfig) -> int:
    """Return the earliest permitted allocation execution position."""
    config = validate_backtest_config(config)

    return first_signal_position(config) + config.execution_delay


def build_estimation_window(
    index: pd.DatetimeIndex,
    signal_position: int,
    config: BacktestConfig,
) -> EstimationWindow:
    """Build a training window without accessing future observations."""
    config = validate_backtest_config(config)

    validate_historical_index(
        index,
        min_observations=config.minimum_price_observations,
    )

    signal = _validate_position(
        signal_position,
        len(index),
    )

    if signal < first_signal_position(config):
        raise BacktestWindowError("Signal position does not provide sufficient training returns.")

    execution = signal + config.execution_delay

    if execution >= len(index) - 1:
        raise BacktestWindowError(
            "Execution must leave at least one subsequent out-of-sample return observation."
        )

    start = max(0, signal - config.lookback) if config.window_type == "rolling" else 0

    end = signal

    return EstimationWindow(
        training_start_position=start,
        training_end_position=end,
        signal_position=signal,
        execution_position=execution,
        training_start_date=index[start],
        training_end_date=index[end],
        signal_date=index[signal],
        execution_date=index[execution],
    )


def extract_training_prices(
    prices: pd.DataFrame,
    window: EstimationWindow,
) -> pd.DataFrame:
    """Extract an independent historical price window."""
    if not isinstance(prices, pd.DataFrame):
        raise BacktestWindowError("Training prices must originate from a DataFrame.")

    if not isinstance(window, EstimationWindow):
        raise BacktestWindowError("window must be an EstimationWindow instance.")

    if not isinstance(prices.index, pd.DatetimeIndex):
        raise BacktestWindowError("Training prices require a DatetimeIndex.")

    start = _validate_position(
        window.training_start_position,
        len(prices),
    )

    end = _validate_position(
        window.training_end_position,
        len(prices),
    )

    if not start < end:
        raise BacktestWindowError("Training start must precede training end.")

    if not (end == window.signal_position and end < window.execution_position < len(prices) - 1):
        raise BacktestWindowError("Training, signal, and execution positions are inconsistent.")

    if (
        prices.index[start] != window.training_start_date
        or prices.index[end] != window.training_end_date
        or prices.index[end] != window.signal_date
        or prices.index[window.execution_position] != window.execution_date
    ):
        raise BacktestWindowError("Training window does not match historical price dates.")

    result = prices.iloc[window.price_slice].copy(deep=True)

    if len(result) != window.training_price_count:
        raise BacktestWindowError("Training price window has an unexpected length.")

    return result


def extract_training_returns(
    returns: pd.DataFrame,
    window: EstimationWindow,
) -> pd.DataFrame:
    """Extract returns ending no later than the historical signal date.

    The caller must supply a return matrix derived from the same
    validated price matrix used to construct the estimation window.
    """
    if not isinstance(returns, pd.DataFrame):
        raise BacktestWindowError("Training returns must originate from a DataFrame.")

    if not isinstance(window, EstimationWindow):
        raise BacktestWindowError("window must be an EstimationWindow instance.")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise BacktestWindowError("Training returns require a DatetimeIndex.")

    start = window.training_start_position
    end = window.training_end_position

    if not 0 <= start < end <= len(returns):
        raise BacktestWindowError("Training return positions are out of bounds.")

    if not (end == window.signal_position and end < window.execution_position <= len(returns) - 1):
        raise BacktestWindowError("Training return window has inconsistent execution positions.")

    result = returns.iloc[window.return_slice].copy(deep=True)

    if len(result) != window.training_return_count:
        raise BacktestWindowError("Training return window has an unexpected length.")

    if result.index[-1] != window.signal_date:
        raise BacktestWindowError("Training returns do not match the signal date.")

    if (
        not result.index.is_monotonic_increasing
        or not result.index.is_unique
        or result.index.hasnans
    ):
        raise BacktestWindowError("Training return dates must be strictly chronological.")

    if result.index[0] <= window.training_start_date:
        raise BacktestWindowError("Training returns must follow the first training price.")

    if (result.index >= window.execution_date).any():
        raise BacktestWindowError("Training returns cannot include execution or future dates.")

    return result
