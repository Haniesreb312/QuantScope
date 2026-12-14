"""Forward realized volatility targets for financial forecasting."""

from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)


def calculate_forward_realized_volatility(
    prices: pd.Series,
    horizon: int = 21,
    periods_per_year: int = 252,
) -> pd.Series:
    """Calculate annualized forward realized volatility.

    A target at observation t uses logarithmic returns from
    observations t+1 through t+horizon.

    The final horizon observations have unavailable targets and
    remain NaN. No future observations are imputed.

    This function constructs supervised learning labels, not
    real-time predictive features.
    """
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer.")

    if (
        isinstance(periods_per_year, (bool, np.bool_))
        or not isinstance(periods_per_year, Integral)
        or periods_per_year < 1
    ):
        raise ValueError("Periods per year must be a positive integer.")

    horizon = int(horizon)
    periods_per_year = int(periods_per_year)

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

    if len(prices) < horizon + 1:
        raise ValueError("Insufficient price observations for the forecast horizon.")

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

    log_prices = pd.Series(
        np.log(values),
        index=prices.index,
        dtype="float64",
    )

    squared_returns = log_prices.diff().pow(2)

    forward_variance = (
        squared_returns.rolling(
            window=horizon,
            min_periods=horizon,
        )
        .mean()
        .shift(-horizon)
    )

    with np.errstate(over="raise", invalid="raise"):
        try:
            volatility = np.sqrt(forward_variance * periods_per_year)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Forward volatility calculation failed.") from exc

    valid_targets = volatility.iloc[:-horizon]

    if not np.isfinite(valid_targets.to_numpy()).all():
        raise ValueError("Forward volatility contains nonfinite targets.")

    return volatility.rename(f"forward_volatility_{horizon}")
