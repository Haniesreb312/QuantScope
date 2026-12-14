"""Evaluation metrics for out-of-sample financial volatility forecasts."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)

VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True, slots=True)
class ForecastMetrics:
    """Evaluation statistics for aligned volatility forecasts."""

    observation_count: int
    mae: float
    rmse: float
    median_absolute_error: float
    bias: float
    r_squared: float | None
    qlike: float
    correlation: float | None
    mean_actual: float
    mean_forecast: float

    def to_dict(self) -> dict:
        """Return JSON-compatible evaluation statistics."""
        return asdict(self)


def _validate_series(
    series: pd.Series,
    name: str,
) -> np.ndarray:
    """Validate nonnegative financial forecast observations."""
    if not isinstance(series, pd.Series):
        raise ValueError(f"{name} must be a pandas Series.")

    if series.empty:
        raise ValueError(f"{name} cannot be empty.")

    index = series.index

    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"{name} requires a DatetimeIndex.")

    if (
        index.hasnans
        or index.tz is not None
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError(f"{name} has invalid chronology.")

    if (
        not is_numeric_dtype(series.dtype)
        or is_bool_dtype(series.dtype)
        or is_complex_dtype(series.dtype)
    ):
        raise ValueError(f"{name} must contain real numeric values.")

    values = series.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values.")

    if (values < 0.0).any():
        raise ValueError(f"{name} cannot contain negative volatility.")

    return values


def _calculate_qlike(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    """Calculate variance QLIKE using a documented positive floor."""
    actual_variance = np.maximum(
        actual**2,
        VARIANCE_FLOOR,
    )

    predicted_variance = np.maximum(
        predicted**2,
        VARIANCE_FLOOR,
    )

    ratio = actual_variance / predicted_variance

    loss = ratio - np.log(ratio) - 1.0

    return float(np.mean(np.maximum(loss, 0.0)))


def evaluate_volatility_forecast(
    actual: pd.Series,
    predicted: pd.Series,
) -> ForecastMetrics:
    """Evaluate aligned historical volatility predictions.

    Bias is forecast minus actual volatility.

    Undefined R-squared and correlation values are returned as
    None rather than NaN or infinity.

    Volatility is represented as a decimal annualized quantity.
    """
    y = _validate_series(actual, "Actual volatility")

    forecast = _validate_series(
        predicted,
        "Predicted volatility",
    )

    if not actual.index.equals(predicted.index):
        raise ValueError("Actual and predicted observations must align exactly.")

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            errors = forecast - y

            absolute_errors = np.abs(errors)

            mae = float(np.mean(absolute_errors))

            rmse = float(np.sqrt(np.mean(errors**2)))

            median_error = float(np.median(absolute_errors))

            bias = float(np.mean(errors))

            mean_actual = float(np.mean(y))
            mean_forecast = float(np.mean(forecast))

            centered_actual = y - mean_actual

            centered_forecast = forecast - mean_forecast

            actual_sum_squares = float(np.sum(centered_actual**2))

            forecast_sum_squares = float(np.sum(centered_forecast**2))

            r_squared = None
            correlation = None

            actual_varies = len(y) >= 2 and not (y == y[0]).all() and actual_sum_squares > 0.0

            forecast_varies = (
                len(y) >= 2 and not (forecast == forecast[0]).all() and forecast_sum_squares > 0.0
            )

            if actual_varies:
                r_squared = float(1.0 - np.sum(errors**2) / actual_sum_squares)

            if actual_varies and forecast_varies:
                correlation = float(
                    np.clip(
                        np.dot(
                            centered_actual / np.sqrt(actual_sum_squares),
                            centered_forecast / np.sqrt(forecast_sum_squares),
                        ),
                        -1.0,
                        1.0,
                    )
                )

            qlike = _calculate_qlike(y, forecast)

    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Forecast metric calculation failed.") from exc

    required = (
        mae,
        rmse,
        median_error,
        bias,
        qlike,
        mean_actual,
        mean_forecast,
    )

    if not np.isfinite(required).all():
        raise ValueError("Forecast metrics must be finite.")

    for optional in (r_squared, correlation):
        if optional is not None and not np.isfinite(optional):
            raise ValueError("Forecast metrics must be finite.")

    return ForecastMetrics(
        observation_count=len(y),
        mae=mae,
        rmse=rmse,
        median_absolute_error=median_error,
        bias=bias,
        r_squared=r_squared,
        qlike=qlike,
        correlation=correlation,
        mean_actual=mean_actual,
        mean_forecast=mean_forecast,
    )


def compare_volatility_forecasts(
    actual: pd.Series,
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate multiple forecasting models and rank them by RMSE."""
    if not isinstance(forecasts, pd.DataFrame):
        raise ValueError("Forecasts must be a pandas DataFrame.")

    if forecasts.empty:
        raise ValueError("Forecast collection cannot be empty.")

    if not forecasts.columns.is_unique:
        raise ValueError("Forecast model names must be unique.")

    if any(not isinstance(column, str) or not column.strip() for column in forecasts.columns):
        raise ValueError("Forecast model names must be nonempty strings.")

    if not forecasts.index.equals(actual.index):
        raise ValueError("Forecast and actual observation dates must align.")

    results = {}

    for name in forecasts.columns:
        metrics = evaluate_volatility_forecast(
            actual,
            forecasts[name],
        )

        results[name] = metrics.to_dict()

    result = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    result.index.name = "model"

    return result.sort_values(
        "rmse",
        kind="stable",
    )
