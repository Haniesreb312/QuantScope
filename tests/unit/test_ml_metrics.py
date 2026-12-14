"""Unit tests for financial volatility forecasting metrics."""

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.metrics import (
    VARIANCE_FLOOR,
    compare_volatility_forecasts,
    evaluate_volatility_forecast,
)


@pytest.fixture
def actual():
    return pd.Series(
        [0.10, 0.15, 0.20, 0.25, 0.30],
        index=pd.bdate_range(
            "2024-01-02",
            periods=5,
        ),
        name="actual",
    )


@pytest.fixture
def predicted(actual):
    return pd.Series(
        [0.12, 0.14, 0.25, 0.22, 0.28],
        index=actual.index,
        name="predicted",
    )


def test_perfect_forecast(actual):
    result = evaluate_volatility_forecast(
        actual,
        actual,
    )

    assert result.mae == 0.0
    assert result.rmse == 0.0
    assert result.median_absolute_error == 0.0
    assert result.bias == 0.0
    assert result.qlike == 0.0
    assert result.r_squared == 1.0
    assert result.correlation == pytest.approx(1.0)


def test_mae(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    expected = np.mean(np.abs(predicted.to_numpy() - actual.to_numpy()))

    assert result.mae == pytest.approx(expected)


def test_rmse(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    expected = np.sqrt(np.mean((predicted.to_numpy() - actual.to_numpy()) ** 2))

    assert result.rmse == pytest.approx(expected)
    assert result.rmse >= result.mae


def test_median_absolute_error(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    expected = np.median(np.abs(predicted.to_numpy() - actual.to_numpy()))

    assert result.median_absolute_error == pytest.approx(expected)


def test_bias(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    assert result.bias == pytest.approx((predicted - actual).mean())


@pytest.mark.parametrize("offset", [-0.05, 0.05])
def test_bias_direction(actual, offset):
    result = evaluate_volatility_forecast(
        actual,
        actual + offset,
    )

    assert result.bias == pytest.approx(offset)


def test_r_squared(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    y = actual.to_numpy()
    forecast = predicted.to_numpy()

    expected = 1.0 - np.sum((forecast - y) ** 2) / np.sum((y - y.mean()) ** 2)

    assert result.r_squared == pytest.approx(expected)


def test_negative_r_squared(actual):
    result = evaluate_volatility_forecast(
        actual,
        actual + 1.0,
    )

    assert result.r_squared < 0.0


def test_correlation(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    expected = np.corrcoef(
        actual.to_numpy(),
        predicted.to_numpy(),
    )[0, 1]

    assert result.correlation == pytest.approx(expected)


def test_negative_correlation(actual):
    reversed_forecast = pd.Series(
        actual.to_numpy()[::-1],
        index=actual.index,
    )

    result = evaluate_volatility_forecast(
        actual,
        reversed_forecast,
    )

    assert result.correlation == pytest.approx(-1.0)


def test_qlike_variance_definition(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    ratio = actual.to_numpy() ** 2 / predicted.to_numpy() ** 2

    expected = np.mean(ratio - np.log(ratio) - 1.0)

    assert result.qlike == pytest.approx(expected)


def test_zero_variance_floor(actual):
    zero = actual * 0.0

    result = evaluate_volatility_forecast(
        actual,
        zero,
    )

    ratio = actual.to_numpy() ** 2 / VARIANCE_FLOOR

    expected = np.mean(ratio - np.log(ratio) - 1.0)

    assert result.qlike == pytest.approx(expected)
    assert np.isfinite(result.qlike)


def test_zero_actual_and_predicted(actual):
    zero = actual * 0.0

    result = evaluate_volatility_forecast(
        zero,
        zero,
    )

    assert result.mae == 0.0
    assert result.qlike == 0.0
    assert result.r_squared is None
    assert result.correlation is None


def test_constant_actual(actual, predicted):
    constant = actual * 0.0 + 0.2

    result = evaluate_volatility_forecast(
        constant,
        predicted,
    )

    assert result.r_squared is None
    assert result.correlation is None


def test_constant_prediction(actual):
    constant = actual * 0.0 + 0.2

    result = evaluate_volatility_forecast(
        actual,
        constant,
    )

    assert result.r_squared == pytest.approx(
        0.0,
        abs=1e-12,
    )

    assert result.correlation is None


def test_single_observation(actual, predicted):
    result = evaluate_volatility_forecast(
        actual.iloc[:1],
        predicted.iloc[:1],
    )

    assert result.observation_count == 1
    assert result.r_squared is None
    assert result.correlation is None


def test_metadata(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    assert result.observation_count == len(actual)

    assert result.mean_actual == pytest.approx(actual.mean())

    assert result.mean_forecast == pytest.approx(predicted.mean())


def test_serialization(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    encoded = json.dumps(
        result.to_dict(),
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded["observation_count"] == 5


def test_frozen_metrics(actual, predicted):
    result = evaluate_volatility_forecast(
        actual,
        predicted,
    )

    with pytest.raises(FrozenInstanceError):
        result.mae = 999.0


@pytest.mark.parametrize(
    "value",
    [-1.0, np.nan, np.inf, -np.inf],
)
@pytest.mark.parametrize("side", ["actual", "predicted"])
def test_invalid_volatility(
    actual,
    predicted,
    value,
    side,
):
    first = actual.copy()
    second = predicted.copy()

    if side == "actual":
        first.iloc[0] = value
    else:
        second.iloc[0] = value

    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            first,
            second,
        )


@pytest.mark.parametrize(
    "dtype",
    ["str", "bool", "complex128"],
)
def test_invalid_dtype(actual, predicted, dtype):
    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            predicted.astype(dtype),
        )


def test_misaligned_dates(actual, predicted):
    shifted = predicted.copy()

    shifted.index = shifted.index + pd.Timedelta(days=1)

    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            shifted,
        )


def test_empty_series(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual.iloc[:0],
            predicted.iloc[:0],
        )


def test_non_series_input(actual):
    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            actual.to_numpy(),
        )


def test_invalid_index(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            predicted.reset_index(drop=True),
        )


def test_unsorted_index(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            predicted.iloc[::-1],
        )


def test_duplicate_index(actual, predicted):
    duplicate = predicted.copy()

    dates = duplicate.index.to_list()
    dates[1] = dates[0]

    duplicate.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            duplicate,
        )


def test_timezone_aware_index(actual, predicted):
    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            predicted.tz_localize("UTC"),
        )


def test_missing_index_date(actual, predicted):
    invalid = predicted.copy()

    dates = invalid.index.to_list()
    dates[0] = pd.NaT

    invalid.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            invalid,
        )


def test_overflow_rejected(actual):
    huge = actual * 0.0 + 1e200

    with pytest.raises(ValueError):
        evaluate_volatility_forecast(
            actual,
            huge,
        )


def test_compare_models(actual, predicted):
    forecasts = pd.DataFrame(
        {
            "ordinary": predicted,
            "perfect": actual,
            "poor": actual + 1.0,
        }
    )

    result = compare_volatility_forecasts(
        actual,
        forecasts,
    )

    assert list(result.index) == [
        "perfect",
        "ordinary",
        "poor",
    ]

    assert result.index.name == "model"

    assert result.loc["perfect", "rmse"] == 0.0


def test_equal_model_ranking(actual):
    forecasts = pd.DataFrame(
        {
            "model_a": actual,
            "model_b": actual,
        }
    )

    result = compare_volatility_forecasts(
        actual,
        forecasts,
    )

    assert list(result.index) == [
        "model_a",
        "model_b",
    ]


def test_duplicate_model_names(actual):
    forecasts = pd.concat(
        [actual, actual],
        axis=1,
    )

    with pytest.raises(ValueError):
        compare_volatility_forecasts(
            actual,
            forecasts,
        )


@pytest.mark.parametrize("name", ["", " ", 42])
def test_invalid_model_name(actual, name):
    forecasts = pd.DataFrame({name: actual})

    with pytest.raises(ValueError):
        compare_volatility_forecasts(
            actual,
            forecasts,
        )


def test_empty_forecasts(actual):
    with pytest.raises(ValueError):
        compare_volatility_forecasts(
            actual,
            pd.DataFrame(index=actual.index),
        )


def test_non_dataframe_forecasts(actual):
    with pytest.raises(ValueError):
        compare_volatility_forecasts(
            actual,
            actual,
        )


def test_misaligned_forecast_collection(actual):
    forecasts = pd.DataFrame({"model": actual.iloc[1:]})

    with pytest.raises(ValueError):
        compare_volatility_forecasts(
            actual,
            forecasts,
        )


def test_inputs_not_modified(actual, predicted):
    original_actual = actual.copy(deep=True)
    original_predicted = predicted.copy(deep=True)

    evaluate_volatility_forecast(
        actual,
        predicted,
    )

    pd.testing.assert_series_equal(
        actual,
        original_actual,
    )

    pd.testing.assert_series_equal(
        predicted,
        original_predicted,
    )
