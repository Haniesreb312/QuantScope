"""Dedicated tests for quantitative analytics input validation."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.validation import (
    validate_confidence_level,
    validate_financial_data,
    validate_periods_per_year,
    validate_prices,
    validate_returns,
)


class TestFinancialDataValidation:
    @pytest.mark.parametrize(
        "data",
        [
            pd.Series([1.0, 2.0, 3.0]),
            pd.Series([1, 2, 3]),
            pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}),
            pd.Series([-1.0, 0.0, 1.0]),
            pd.Series([1.0, 2.0], dtype="Float64"),
        ],
    )
    def test_valid_financial_data(self, data):
        validate_financial_data(data)

    @pytest.mark.parametrize(
        "data",
        [
            [1, 2, 3],
            np.array([1, 2, 3]),
            {"A": [1, 2, 3]},
            None,
            1.0,
        ],
    )
    def test_invalid_input_types(self, data):
        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    @pytest.mark.parametrize(
        "minimum",
        [0, -1, True, 2.5, "2", None],
    )
    def test_invalid_minimum_observations(self, minimum):
        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(
                pd.Series([1.0, 2.0]),
                min_observations=minimum,
            )

    @pytest.mark.parametrize(
        "data",
        [
            pd.Series([], dtype="float64"),
            pd.DataFrame(),
            pd.DataFrame(index=[1, 2]),
        ],
    )
    def test_empty_data(self, data):
        with pytest.raises(InsufficientDataError):
            validate_financial_data(data)

    def test_insufficient_observations(self):
        with pytest.raises(InsufficientDataError):
            validate_financial_data(
                pd.Series([1.0]),
                min_observations=2,
            )

    def test_duplicate_index(self):
        data = pd.Series(
            [1.0, 2.0],
            index=[1, 1],
        )

        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    def test_missing_index(self):
        data = pd.Series(
            [1.0, 2.0],
            index=pd.DatetimeIndex(["2024-01-01", pd.NaT]),
        )

        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    def test_unsorted_index(self):
        data = pd.Series(
            [1.0, 2.0],
            index=[2, 1],
        )

        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    def test_duplicate_columns(self):
        data = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            columns=["A", "A"],
        )

        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    @pytest.mark.parametrize(
        "data",
        [
            pd.Series(["1", "2"]),
            pd.Series([True, False]),
            pd.Series([1 + 2j, 2 + 3j]),
            pd.Series([1, "invalid"]),
            pd.DataFrame({"A": [1.0, 2.0], "B": ["a", "b"]}),
        ],
    )
    def test_invalid_numeric_types(self, data):
        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    @pytest.mark.parametrize(
        "invalid_value",
        [np.nan, np.inf, -np.inf],
    )
    def test_invalid_numeric_values(self, invalid_value):
        data = pd.Series([1.0, invalid_value])

        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    def test_nullable_missing_value(self):
        data = pd.Series(
            [1.0, pd.NA],
            dtype="Float64",
        )

        with pytest.raises(AnalyticsValidationError):
            validate_financial_data(data)

    def test_input_not_modified(self):
        data = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})

        original = data.copy(deep=True)

        validate_financial_data(data)

        pd.testing.assert_frame_equal(data, original)


class TestPriceValidation:
    def test_valid_prices(self):
        validate_prices(pd.Series([100.0, 120.0, 80.0]))

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, -100.0, np.nan, np.inf],
    )
    def test_invalid_prices(self, value):
        with pytest.raises(AnalyticsValidationError):
            validate_prices(pd.Series([100.0, value]))

    def test_single_price_default_rejected(self):
        with pytest.raises(InsufficientDataError):
            validate_prices(pd.Series([100.0]))

    def test_single_price_explicitly_allowed(self):
        validate_prices(
            pd.Series([100.0]),
            min_observations=1,
        )


class TestReturnValidation:
    @pytest.mark.parametrize(
        "value",
        [-0.999, -0.5, 0.0, 0.5, 2.0],
    )
    def test_valid_return(self, value):
        validate_returns(pd.Series([value]))

    @pytest.mark.parametrize(
        "value",
        [-1.0, -1.5, -2.0, np.nan, np.inf],
    )
    def test_invalid_return(self, value):
        with pytest.raises(AnalyticsValidationError):
            validate_returns(pd.Series([value]))

    def test_insufficient_returns(self):
        with pytest.raises(InsufficientDataError):
            validate_returns(
                pd.Series([0.01]),
                min_observations=2,
            )


class TestAnnualizationFrequency:
    @pytest.mark.parametrize(
        "frequency",
        [1, 12, 52, 252, 365],
    )
    def test_valid_frequency(self, frequency):
        validate_periods_per_year(frequency)

    @pytest.mark.parametrize(
        "frequency",
        [0, -1, True, False, 2.5, "252", None],
    )
    def test_invalid_frequency(self, frequency):
        with pytest.raises(AnalyticsValidationError):
            validate_periods_per_year(frequency)


class TestConfidenceLevel:
    @pytest.mark.parametrize(
        "confidence",
        [0.01, 0.50, 0.90, 0.95, 0.99, 0.999],
    )
    def test_valid_confidence(self, confidence):
        validate_confidence_level(confidence)

    @pytest.mark.parametrize(
        "confidence",
        [
            0.0,
            1.0,
            -0.1,
            1.1,
            True,
            False,
            np.nan,
            np.inf,
            -np.inf,
            "0.95",
            None,
        ],
    )
    def test_invalid_confidence(self, confidence):
        with pytest.raises(AnalyticsValidationError):
            validate_confidence_level(confidence)
