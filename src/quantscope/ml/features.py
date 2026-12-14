"""Leakage-safe historical features for financial volatility forecasting."""

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)

from quantscope.ml.config import (
    MAX_HISTORICAL_OBSERVATIONS,
    MLConfig,
)


def validate_feature_prices(
    prices: pd.Series,
    config: MLConfig,
) -> pd.Series:
    """Validate prices used for historical feature construction."""
    if not isinstance(config, MLConfig):
        raise ValueError("Configuration must be an MLConfig instance.")

    if not isinstance(prices, pd.Series):
        raise ValueError("Prices must be a pandas Series.")

    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Prices must have a DatetimeIndex.")

    if prices.index.hasnans:
        raise ValueError("Price dates cannot contain missing values.")

    if prices.index.tz is not None:
        raise ValueError("Price dates must be timezone-naive.")

    if not prices.index.is_unique:
        raise ValueError("Price dates must be unique.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Price dates must be chronologically ordered.")

    if len(prices) < config.minimum_feature_observations:
        raise ValueError("Insufficient historical observations for feature construction.")

    if len(prices) > MAX_HISTORICAL_OBSERVATIONS:
        raise ValueError("Historical observation limit exceeded.")

    if (
        not is_numeric_dtype(prices.dtype)
        or is_bool_dtype(prices.dtype)
        or is_complex_dtype(prices.dtype)
    ):
        raise ValueError("Prices must contain real numeric values.")

    values = prices.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError("Prices must contain finite values.")

    if (values <= 0.0).any():
        raise ValueError("Prices must be strictly positive.")

    return pd.Series(
        values,
        index=prices.index,
        name=prices.name,
        dtype="float64",
    )


def feature_names(
    config: MLConfig,
) -> tuple[str, ...]:
    """Return deterministic feature names in their model input order."""
    if not isinstance(config, MLConfig):
        raise ValueError("Configuration must be an MLConfig instance.")

    names = [
        "log_return",
        "absolute_return",
        "squared_return",
    ]

    for window in config.feature_windows:
        names.extend(
            [
                f"realized_volatility_{window}",
                f"downside_volatility_{window}",
                f"mean_return_{window}",
                f"momentum_{window}",
            ]
        )

    names.append("ewma_volatility")

    return tuple(names)


def build_volatility_features(
    prices: pd.Series,
    config: MLConfig | None = None,
) -> pd.DataFrame:
    """Construct historical features without accessing future prices.

    All features at observation t use information available up to and
    including the closing price at observation t.

    Incomplete historical windows remain missing. No backfilling,
    centered rolling windows, or future observations are used.
    """
    current = MLConfig() if config is None else config

    validated = validate_feature_prices(
        prices,
        current,
    )

    log_prices = np.log(validated)
    returns = log_prices.diff()

    squared = returns.pow(2)

    downside_squared = returns.clip(upper=0.0).pow(2)

    features = {
        "log_return": returns,
        "absolute_return": returns.abs(),
        "squared_return": squared,
    }

    annualization = current.periods_per_year

    for window in current.feature_windows:
        historical_variance = squared.rolling(
            window=window,
            min_periods=window,
        ).mean()

        downside_variance = downside_squared.rolling(
            window=window,
            min_periods=window,
        ).mean()

        historical_mean = returns.rolling(
            window=window,
            min_periods=window,
        ).mean()

        momentum = returns.rolling(
            window=window,
            min_periods=window,
        ).sum()

        features[f"realized_volatility_{window}"] = np.sqrt(historical_variance * annualization)

        features[f"downside_volatility_{window}"] = np.sqrt(downside_variance * annualization)

        features[f"mean_return_{window}"] = historical_mean

        features[f"momentum_{window}"] = momentum

    ewma_variance = squared.ewm(
        alpha=1.0 - current.ewma_decay,
        adjust=False,
        min_periods=1,
    ).mean()

    features["ewma_volatility"] = np.sqrt(ewma_variance * annualization)

    frame = pd.DataFrame(
        features,
        index=validated.index,
        dtype="float64",
    )

    frame = frame.loc[:, list(feature_names(current))]

    if np.isinf(frame.to_numpy()).any():
        raise ValueError("Feature construction produced infinite values.")

    complete = frame.iloc[current.maximum_feature_window :]

    if not np.isfinite(complete.to_numpy()).all():
        raise ValueError("Complete historical feature rows must be finite.")

    return frame
