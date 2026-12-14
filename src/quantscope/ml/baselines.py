"""Statistical baseline models for financial volatility forecasting."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)

from quantscope.ml.config import MLConfig
from quantscope.ml.features import validate_feature_prices

BASELINE_NAMES = (
    "historical_volatility",
    "ewma",
    "historical_mean",
)


def _validate_training_targets(
    targets: pd.Series,
) -> np.ndarray:
    """Validate training-only volatility labels."""
    if not isinstance(targets, pd.Series):
        raise ValueError("Training targets must be a pandas Series.")

    if targets.empty:
        raise ValueError("Training targets cannot be empty.")

    if (
        not is_numeric_dtype(targets.dtype)
        or is_bool_dtype(targets.dtype)
        or is_complex_dtype(targets.dtype)
    ):
        raise ValueError("Training targets must contain real numeric values.")

    values = targets.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError("Training targets must be finite.")

    if (values < 0.0).any():
        raise ValueError("Training targets cannot be negative.")

    return values


def _validate_forecast_index(
    index: pd.DatetimeIndex,
) -> None:
    """Validate chronological prediction dates."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Forecast index must be a DatetimeIndex.")

    if (
        index.empty
        or index.hasnans
        or index.tz is not None
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Invalid forecast chronology.")


@dataclass(frozen=True, slots=True)
class HistoricalMeanBaseline:
    """Constant forecast estimated exclusively from training labels."""

    mean_volatility: float

    def __post_init__(self):
        if isinstance(self.mean_volatility, (bool, np.bool_)) or not isinstance(
            self.mean_volatility, Real
        ):
            raise ValueError("Mean volatility must be a real number.")

        value = float(self.mean_volatility)

        if not np.isfinite(value) or value < 0.0:
            raise ValueError("Mean volatility must be finite and nonnegative.")

        object.__setattr__(self, "mean_volatility", value)

    def predict(
        self,
        index: pd.DatetimeIndex,
    ) -> pd.Series:
        """Return the constant forecast for requested dates."""
        _validate_forecast_index(index)

        return pd.Series(
            self.mean_volatility,
            index=index,
            name="historical_mean",
            dtype="float64",
        )


def fit_historical_mean(
    training_targets: pd.Series,
) -> HistoricalMeanBaseline:
    """Fit the constant baseline using training targets only."""
    values = _validate_training_targets(training_targets)

    scale = float(values.max())

    average = 0.0 if scale == 0.0 else float(np.mean(values / scale) * scale)

    return HistoricalMeanBaseline(
        mean_volatility=average,
    )


def calculate_historical_volatility(
    prices: pd.Series,
    config: MLConfig | None = None,
) -> pd.Series:
    """Forecast volatility using trailing horizon-length log returns."""
    current = MLConfig() if config is None else config

    validated = validate_feature_prices(
        prices,
        current,
    )

    if len(validated) <= current.forecast_horizon:
        raise ValueError("Insufficient observations for historical volatility.")

    returns = np.log(validated).diff()

    variance = (
        returns.pow(2)
        .rolling(
            window=current.forecast_horizon,
            min_periods=current.forecast_horizon,
        )
        .mean()
    )

    result = np.sqrt(variance * current.periods_per_year)

    return result.rename("historical_volatility")


def calculate_ewma_volatility(
    prices: pd.Series,
    config: MLConfig | None = None,
) -> pd.Series:
    """Forecast volatility using exponentially weighted variance."""
    current = MLConfig() if config is None else config

    validated = validate_feature_prices(
        prices,
        current,
    )

    squared_returns = np.log(validated).diff().pow(2)

    variance = squared_returns.ewm(
        alpha=1.0 - current.ewma_decay,
        adjust=False,
        min_periods=1,
    ).mean()

    result = np.sqrt(variance * current.periods_per_year)

    return result.rename("ewma")


def build_baseline_forecasts(
    prices: pd.Series,
    prediction_dates: pd.DatetimeIndex,
    training_targets: pd.Series,
    config: MLConfig | None = None,
) -> pd.DataFrame:
    """Generate aligned statistical forecasts.

    Dynamic forecasts use information through each prediction date.
    The constant baseline uses only the supplied training labels.

    The caller must ensure training labels were available before
    the requested prediction period.
    """
    current = MLConfig() if config is None else config

    _validate_forecast_index(prediction_dates)

    historical = calculate_historical_volatility(
        prices,
        current,
    )

    ewma = calculate_ewma_volatility(
        prices,
        current,
    )

    if not prediction_dates.isin(historical.index).all():
        raise ValueError("Prediction dates must exist in the price history.")

    mean_model = fit_historical_mean(training_targets)

    forecasts = pd.DataFrame(
        {
            "historical_volatility": historical.loc[prediction_dates],
            "ewma": ewma.loc[prediction_dates],
            "historical_mean": mean_model.predict(prediction_dates),
        },
        index=prediction_dates,
        dtype="float64",
    )

    values = forecasts.to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Baseline forecasts require complete historical observations.")

    if (values < 0.0).any():
        raise ValueError("Volatility forecasts cannot be negative.")

    return forecasts
