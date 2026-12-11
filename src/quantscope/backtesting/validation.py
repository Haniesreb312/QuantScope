"""Historical financial input validation for strategy backtesting."""

import numpy as np
import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.validation import validate_prices
from quantscope.backtesting.config import MAX_ASSETS, BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
    BacktestValidationError,
)
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.validation import (
    validate_assets,
    validate_weights,
)


def validate_backtest_config(config: object) -> BacktestConfig:
    """Validate the backtesting configuration object."""
    if not isinstance(config, BacktestConfig):
        raise BacktestConfigurationError("config must be a BacktestConfig instance.")

    return config


def validate_backtest_assets(assets: list[str]) -> list[str]:
    """Validate ordered financial asset identifiers."""
    try:
        validated = validate_assets(assets)
    except PortfolioError as exc:
        raise BacktestDataError(str(exc)) from exc

    if len(validated) > MAX_ASSETS:
        raise BacktestDataError(f"Backtesting supports at most {MAX_ASSETS} assets.")

    return validated


def validate_historical_index(
    index: object,
    min_observations: int = 2,
) -> pd.DatetimeIndex:
    """Validate a strictly chronological daily observation index."""
    if (
        isinstance(min_observations, (bool, np.bool_))
        or not isinstance(min_observations, (int, np.integer))
        or min_observations < 1
    ):
        raise BacktestValidationError("min_observations must be a positive integer.")

    if not isinstance(index, pd.DatetimeIndex):
        raise BacktestDataError("Historical observations require a DatetimeIndex.")

    if len(index) < min_observations:
        raise BacktestDataError(
            f"At least {min_observations} historical observations are required."
        )

    if index.hasnans:
        raise BacktestDataError("Historical dates cannot contain missing values.")

    if index.tz is not None:
        raise BacktestDataError("Historical trading dates must be timezone-naive.")

    if not index.is_unique:
        raise BacktestDataError("Historical trading dates must be unique.")

    if not index.is_monotonic_increasing:
        raise BacktestDataError("Historical trading dates must be strictly increasing.")

    if not index.equals(index.normalize()):
        raise BacktestDataError("Historical trading dates cannot contain intraday timestamps.")

    return index


def validate_backtest_prices(
    prices: object,
    config: BacktestConfig,
) -> pd.DataFrame:
    """Validate a complete, aligned historical price matrix."""
    config = validate_backtest_config(config)

    if not isinstance(prices, pd.DataFrame):
        raise BacktestDataError("Historical prices must be a pandas DataFrame.")

    if isinstance(prices.columns, pd.MultiIndex):
        raise BacktestDataError("Historical asset columns cannot use a MultiIndex.")

    validate_backtest_assets(prices.columns.tolist())

    validate_historical_index(
        prices.index,
        min_observations=config.minimum_price_observations,
    )

    config.validate_workload(
        prices.shape[1],
        prices.shape[0],
    )

    try:
        validate_prices(
            prices,
            min_observations=config.minimum_price_observations,
        )
    except AnalyticsError as exc:
        raise BacktestDataError(str(exc)) from exc

    try:
        result = prices.astype(np.float64).copy(deep=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BacktestDataError("Historical prices cannot be represented as float64.") from exc

    values = result.to_numpy()

    if not np.isfinite(values).all():
        raise BacktestDataError("Historical prices must contain only finite values.")

    if (values <= 0.0).any():
        raise BacktestDataError("Historical prices must be strictly positive.")

    return result


def calculate_backtest_returns(
    prices: pd.DataFrame,
    config: BacktestConfig,
) -> pd.DataFrame:
    """Calculate returns labeled by their ending observation dates."""
    validated = validate_backtest_prices(prices, config)

    values = validated.to_numpy(dtype=np.float64)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            returns = values[1:] / values[:-1] - 1.0

    except FloatingPointError as exc:
        raise BacktestDataError("Historical return calculation exceeded numerical limits.") from exc

    if not np.isfinite(returns).all():
        raise BacktestDataError("Historical returns must be finite.")

    if (returns <= -1.0).any():
        raise BacktestDataError("Historical returns must be greater than -100%.")

    return pd.DataFrame(
        returns,
        index=validated.index[1:],
        columns=validated.columns,
    )


def validate_backtest_weights(
    weights: object,
    assets: list[str],
) -> pd.Series:
    """Validate long-only allocations and align them by asset label."""
    validated_assets = validate_backtest_assets(assets)

    try:
        return validate_weights(
            weights,
            validated_assets,
        )
    except PortfolioError as exc:
        raise BacktestValidationError(str(exc)) from exc


def validate_benchmark_prices(
    benchmark: object,
    expected_index: pd.DatetimeIndex,
) -> pd.Series:
    """Validate benchmark prices aligned exactly with portfolio prices."""
    validate_historical_index(expected_index)

    if not isinstance(benchmark, pd.Series):
        raise BacktestDataError("Benchmark prices must be a pandas Series.")

    validate_historical_index(benchmark.index)

    if not benchmark.index.equals(expected_index):
        raise BacktestDataError("Benchmark dates must exactly match portfolio observation dates.")

    try:
        validate_prices(
            benchmark,
            min_observations=2,
        )
    except AnalyticsError as exc:
        raise BacktestDataError(str(exc)) from exc

    try:
        result = benchmark.astype(np.float64).copy(deep=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BacktestDataError("Benchmark prices cannot be represented as float64.") from exc

    values = result.to_numpy()

    if not np.isfinite(values).all():
        raise BacktestDataError("Benchmark prices must be finite.")

    if (values <= 0.0).any():
        raise BacktestDataError("Benchmark prices must be strictly positive.")

    return result
