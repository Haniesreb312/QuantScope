"""Mathematical tests for drawdown analysis."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.drawdown import (
    calculate_current_drawdown,
    calculate_drawdown,
    calculate_drawdown_duration,
    calculate_max_drawdown,
    calculate_max_drawdown_duration,
    calculate_running_peak,
)
from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    InsufficientDataError,
)


@pytest.fixture
def prices():
    return pd.Series(
        [100.0, 120.0, 90.0, 108.0, 120.0, 132.0, 99.0],
        name="TEST",
    )


@pytest.fixture
def price_matrix(prices):
    return pd.DataFrame(
        {
            "A": prices,
            "B": [100.0, 110.0, 121.0, 130.0, 135.0, 140.0, 150.0],
        }
    )


class TestRunningPeak:
    def test_known_peaks(self, prices):
        result = calculate_running_peak(prices)

        np.testing.assert_allclose(
            result,
            [100, 120, 120, 120, 120, 132, 132],
        )

    def test_multi_asset(self, price_matrix):
        result = calculate_running_peak(price_matrix)

        assert result.shape == price_matrix.shape

        np.testing.assert_allclose(
            result["B"],
            price_matrix["B"],
        )


class TestDrawdown:
    def test_known_drawdowns(self, prices):
        result = calculate_drawdown(prices)

        np.testing.assert_allclose(
            result,
            [0.0, 0.0, -0.25, -0.10, 0.0, 0.0, -0.25],
            atol=1e-12,
        )

    def test_maximum_drawdown(self, prices):
        assert calculate_max_drawdown(prices) == pytest.approx(-0.25)

    def test_current_drawdown(self, prices):
        assert calculate_current_drawdown(prices) == pytest.approx(-0.25)

    def test_increasing_prices(self):
        prices = pd.Series([100.0, 110.0, 120.0])

        assert calculate_max_drawdown(prices) == 0.0

    def test_decreasing_prices(self):
        prices = pd.Series([100.0, 80.0, 50.0])

        assert calculate_max_drawdown(prices) == pytest.approx(-0.50)

    def test_constant_prices(self):
        result = calculate_drawdown(pd.Series([100.0, 100.0, 100.0]))

        np.testing.assert_allclose(result, [0.0, 0.0, 0.0])

    def test_recovered_drawdown(self):
        prices = pd.Series([100.0, 80.0, 110.0])

        assert calculate_current_drawdown(prices) == 0.0

        assert calculate_max_drawdown(prices) == pytest.approx(-0.20)

    def test_single_price(self):
        result = calculate_drawdown(pd.Series([100.0]))

        assert result.iloc[0] == 0.0

    def test_multi_asset(self, price_matrix):
        result = calculate_max_drawdown(price_matrix)

        np.testing.assert_allclose(result, [-0.25, 0.0])

        assert result.index.equals(price_matrix.columns)

    def test_multi_asset_current(self, price_matrix):
        result = calculate_current_drawdown(price_matrix)

        np.testing.assert_allclose(result, [-0.25, 0.0])

    def test_drawdown_bounds(self, prices):
        result = calculate_drawdown(prices)

        assert (result <= 0).all()
        assert (result > -1).all()

    def test_index_preserved(self, prices):
        result = calculate_drawdown(prices)

        assert result.index.equals(prices.index)
        assert result.name == prices.name


class TestDrawdownDuration:
    def test_known_durations(self, prices):
        result = calculate_drawdown_duration(prices)

        np.testing.assert_array_equal(
            result,
            [0, 0, 1, 2, 0, 0, 1],
        )

    def test_maximum_duration(self, prices):
        assert calculate_max_drawdown_duration(prices) == 2

    def test_unrecovered_drawdown(self):
        prices = pd.Series([100.0, 90.0, 80.0, 85.0])

        assert calculate_max_drawdown_duration(prices) == 3

    def test_no_drawdown(self):
        prices = pd.Series([100.0, 110.0, 120.0])

        assert calculate_max_drawdown_duration(prices) == 0

    def test_multi_asset_duration(self, price_matrix):
        result = calculate_drawdown_duration(price_matrix)

        np.testing.assert_array_equal(
            result["A"],
            [0, 0, 1, 2, 0, 0, 1],
        )

        np.testing.assert_array_equal(
            result["B"],
            [0, 0, 0, 0, 0, 0, 0],
        )

    def test_multi_asset_maximum_duration(self, price_matrix):
        result = calculate_max_drawdown_duration(price_matrix)

        np.testing.assert_array_equal(result, [2, 0])


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_running_peak,
        calculate_drawdown,
        calculate_max_drawdown,
        calculate_current_drawdown,
        calculate_drawdown_duration,
        calculate_max_drawdown_duration,
    ],
)
class TestInvalidDrawdownInputs:
    def test_invalid_prices(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([100.0, 0.0]))

    def test_missing_prices(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([100.0, np.nan]))

    def test_empty_prices(self, calculator):
        with pytest.raises(InsufficientDataError):
            calculator(pd.Series([], dtype="float64"))

    def test_input_not_modified(self, calculator, prices):
        original = prices.copy(deep=True)

        calculator(prices)

        pd.testing.assert_series_equal(prices, original)
