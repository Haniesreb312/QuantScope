"""Mathematical tests for financial return calculations."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.returns import (
    calculate_cumulative_returns,
    calculate_log_returns,
    calculate_simple_returns,
    calculate_total_return,
    calculate_wealth_index,
)


@pytest.fixture
def prices() -> pd.Series:
    """Create a financial price series with known returns."""
    return pd.Series(
        [100.0, 120.0, 108.0, 118.8],
        index=pd.date_range("2024-01-02", periods=4),
        name="TEST",
    )


@pytest.fixture
def price_matrix(prices: pd.Series) -> pd.DataFrame:
    """Create a multi-asset price matrix."""
    return pd.DataFrame(
        {
            "ASSET_A": prices,
            "ASSET_B": [200.0, 220.0, 242.0, 217.8],
        },
        index=prices.index,
    )


class TestSimpleReturns:
    """Tests for arithmetic financial returns."""

    def test_known_returns(self, prices):
        result = calculate_simple_returns(prices)

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.20, -0.10, 0.10],
            atol=1e-12,
        )

    def test_first_observation_excluded(self, prices):
        result = calculate_simple_returns(prices)

        assert len(result) == len(prices) - 1
        assert result.index.equals(prices.index[1:])

    def test_series_name_preserved(self, prices):
        result = calculate_simple_returns(prices)

        assert result.name == prices.name

    def test_constant_prices(self):
        prices = pd.Series([100.0, 100.0, 100.0])

        result = calculate_simple_returns(prices)

        np.testing.assert_allclose(result, [0.0, 0.0])

    def test_multi_asset_returns(self, price_matrix):
        result = calculate_simple_returns(price_matrix)

        expected = np.array(
            [
                [0.20, 0.10],
                [-0.10, 0.10],
                [0.10, -0.10],
            ]
        )

        assert result.shape == (3, 2)
        assert result.columns.equals(price_matrix.columns)

        np.testing.assert_allclose(
            result.to_numpy(),
            expected,
            atol=1e-12,
        )

    def test_integer_price_input(self):
        result = calculate_simple_returns(pd.Series([100, 110, 121]))

        np.testing.assert_allclose(result, [0.1, 0.1])
        assert result.dtype == np.dtype("float64")

    def test_input_not_modified(self, prices):
        original = prices.copy(deep=True)

        calculate_simple_returns(prices)

        pd.testing.assert_series_equal(prices, original)

    def test_non_finite_result(self):
        extreme_prices = pd.Series([1e-300, 1e300])

        with pytest.raises(AnalyticsCalculationError):
            calculate_simple_returns(extreme_prices)


class TestLogReturns:
    """Tests for continuously compounded returns."""

    def test_known_log_returns(self, prices):
        result = calculate_log_returns(prices)

        expected = np.log([1.2, 0.9, 1.1])

        np.testing.assert_allclose(
            result.to_numpy(),
            expected,
            atol=1e-12,
        )

    def test_log_simple_return_relationship(self, prices):
        simple = calculate_simple_returns(prices)
        logarithmic = calculate_log_returns(prices)

        np.testing.assert_allclose(
            logarithmic,
            np.log1p(simple),
            atol=1e-12,
        )

    def test_log_return_additivity(self, prices):
        result = calculate_log_returns(prices)

        expected = np.log(118.8 / 100.0)

        assert result.sum() == pytest.approx(expected)

    def test_multi_asset_log_returns(self, price_matrix):
        result = calculate_log_returns(price_matrix)

        assert result.shape == (3, 2)
        assert result.index.equals(price_matrix.index[1:])

        expected = np.log([[1.2, 1.1], [0.9, 1.1], [1.1, 0.9]])

        np.testing.assert_allclose(
            result.to_numpy(),
            expected,
            atol=1e-12,
        )

    def test_constant_prices(self):
        result = calculate_log_returns(pd.Series([100.0, 100.0, 100.0]))

        np.testing.assert_allclose(result, [0.0, 0.0])


class TestCumulativeReturns:
    """Tests for compound investment performance."""

    def test_known_compounding(self):
        returns = pd.Series([0.20, -0.10, 0.10])

        result = calculate_cumulative_returns(returns)

        np.testing.assert_allclose(
            result,
            [0.20, 0.08, 0.188],
            atol=1e-12,
        )

    def test_total_return_consistency(self, prices):
        simple = calculate_simple_returns(prices)
        cumulative = calculate_cumulative_returns(simple)

        total = calculate_total_return(prices)

        assert cumulative.iloc[-1] == pytest.approx(total)

    def test_zero_returns(self):
        result = calculate_cumulative_returns(pd.Series([0.0, 0.0, 0.0]))

        np.testing.assert_allclose(result, [0.0, 0.0, 0.0])

    def test_negative_returns(self):
        result = calculate_cumulative_returns(pd.Series([-0.10, -0.10]))

        np.testing.assert_allclose(result, [-0.10, -0.19])

    def test_multi_asset_compounding(self, price_matrix):
        returns = calculate_simple_returns(price_matrix)
        result = calculate_cumulative_returns(returns)

        expected = np.array(
            [
                [0.20, 0.10],
                [0.08, 0.21],
                [0.188, 0.089],
            ]
        )

        np.testing.assert_allclose(
            result.to_numpy(),
            expected,
            atol=1e-12,
        )

    def test_invalid_simple_return(self):
        with pytest.raises(AnalyticsValidationError):
            calculate_cumulative_returns(pd.Series([0.1, -1.0]))

    def test_non_finite_compounding(self):
        with pytest.raises(AnalyticsCalculationError):
            calculate_cumulative_returns(pd.Series([1e200, 1e200]))


class TestTotalReturn:
    """Tests for overall historical financial performance."""

    def test_known_total_return(self, prices):
        result = calculate_total_return(prices)

        assert result == pytest.approx(0.188)
        assert isinstance(result, float)

    def test_negative_total_return(self):
        result = calculate_total_return(pd.Series([100.0, 80.0]))

        assert result == pytest.approx(-0.20)

    def test_multi_asset_total_return(self, price_matrix):
        result = calculate_total_return(price_matrix)

        assert isinstance(result, pd.Series)

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.188, 0.089],
            atol=1e-12,
        )

    def test_non_finite_total_return(self):
        with pytest.raises(AnalyticsCalculationError):
            calculate_total_return(pd.Series([1e-300, 1e300]))


class TestWealthIndex:
    """Tests for normalized investment growth."""

    def test_default_initial_value(self, prices):
        result = calculate_wealth_index(prices)

        np.testing.assert_allclose(
            result,
            [100.0, 120.0, 108.0, 118.8],
        )

    def test_custom_initial_value(self, prices):
        result = calculate_wealth_index(
            prices,
            initial_value=1000.0,
        )

        np.testing.assert_allclose(
            result,
            [1000.0, 1200.0, 1080.0, 1188.0],
        )

    def test_first_observation_preserved(self, prices):
        result = calculate_wealth_index(prices)

        assert result.index.equals(prices.index)
        assert result.iloc[0] == pytest.approx(100.0)

    def test_multi_asset_wealth_index(self, price_matrix):
        result = calculate_wealth_index(
            price_matrix,
            initial_value=1000.0,
        )

        np.testing.assert_allclose(
            result.iloc[0],
            [1000.0, 1000.0],
        )

        np.testing.assert_allclose(
            result.iloc[-1],
            [1188.0, 1089.0],
        )

    def test_wealth_and_cumulative_consistency(self, prices):
        simple = calculate_simple_returns(prices)
        cumulative = calculate_cumulative_returns(simple)
        wealth = calculate_wealth_index(prices, 1000.0)

        np.testing.assert_allclose(
            wealth.iloc[1:].to_numpy(),
            1000.0 * (1.0 + cumulative.to_numpy()),
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "initial_value",
        [0, -100, np.nan, np.inf, -np.inf, True, "100", None],
    )
    def test_invalid_initial_value(self, prices, initial_value):
        with pytest.raises(AnalyticsValidationError):
            calculate_wealth_index(
                prices,
                initial_value=initial_value,
            )

    def test_non_finite_wealth(self):
        with pytest.raises(AnalyticsCalculationError):
            calculate_wealth_index(pd.Series([1e-300, 1e300]))


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_simple_returns,
        calculate_log_returns,
        calculate_total_return,
        calculate_wealth_index,
    ],
)
class TestInvalidPriceInputs:
    """Common input rejection tests for price-based calculations."""

    def test_zero_prices(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([100.0, 0.0]))

    def test_negative_prices(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([100.0, -10.0]))

    def test_missing_prices(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([100.0, np.nan]))

    def test_infinite_prices(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([100.0, np.inf]))

    def test_insufficient_observations(self, calculator):
        with pytest.raises(InsufficientDataError):
            calculator(pd.Series([100.0]))

    def test_empty_prices(self, calculator):
        with pytest.raises(InsufficientDataError):
            calculator(pd.Series([], dtype="float64"))

    def test_unsorted_index(self, calculator):
        prices = pd.Series(
            [100.0, 110.0],
            index=[2, 1],
        )

        with pytest.raises(AnalyticsValidationError):
            calculator(prices)

    def test_duplicate_index(self, calculator):
        prices = pd.Series(
            [100.0, 110.0],
            index=[1, 1],
        )

        with pytest.raises(AnalyticsValidationError):
            calculator(prices)
