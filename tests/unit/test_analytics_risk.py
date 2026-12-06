"""Mathematical tests for financial volatility and downside risk."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.risk import (
    calculate_annualized_downside_deviation,
    calculate_annualized_volatility,
    calculate_downside_deviation,
    calculate_volatility,
)


@pytest.fixture
def returns():
    return pd.Series([0.01, -0.01, 0.03, -0.03])


@pytest.fixture
def return_matrix(returns):
    return pd.DataFrame(
        {
            "A": returns,
            "B": returns * 2,
        }
    )


class TestVolatility:
    def test_known_sample_volatility(self):
        result = calculate_volatility(pd.Series([0.01, 0.03]))

        assert result == pytest.approx(np.sqrt(0.0002))

    def test_constant_returns(self):
        result = calculate_volatility(pd.Series([0.01, 0.01, 0.01]))

        assert result == pytest.approx(0.0, abs=1e-12)

    def test_zero_returns(self):
        result = calculate_volatility(pd.Series([0.0, 0.0]))

        assert result == 0.0

    def test_annualized_volatility(self, returns):
        expected = np.sqrt((0.01**2 + 0.01**2 + 0.03**2 + 0.03**2) / 3) * np.sqrt(252)

        result = calculate_annualized_volatility(returns)

        assert result == pytest.approx(expected)

    def test_custom_frequency(self, returns):
        result = calculate_annualized_volatility(
            returns,
            periods_per_year=12,
        )

        assert result == pytest.approx(calculate_volatility(returns) * np.sqrt(12))

    def test_multi_asset(self, return_matrix):
        result = calculate_volatility(return_matrix)

        assert isinstance(result, pd.Series)
        assert result.index.equals(return_matrix.columns)

        assert result["B"] == pytest.approx(2 * result["A"])

    def test_multi_asset_annualized(self, return_matrix):
        result = calculate_annualized_volatility(return_matrix)

        assert result["B"] == pytest.approx(2 * result["A"])


class TestDownsideDeviation:
    def test_known_downside_deviation(self):
        returns = pd.Series([0.10, -0.05, 0.02, -0.03])

        expected = np.sqrt((0.05**2 + 0.03**2) / 4)

        assert calculate_downside_deviation(returns) == pytest.approx(expected)

    def test_no_negative_returns(self):
        result = calculate_downside_deviation(pd.Series([0.01, 0.02]))

        assert result == 0.0

    def test_all_negative_returns(self):
        result = calculate_downside_deviation(pd.Series([-0.01, -0.03]))

        expected = np.sqrt((0.01**2 + 0.03**2) / 2)

        assert result == pytest.approx(expected)

    def test_nonzero_target(self):
        result = calculate_downside_deviation(
            pd.Series([0.03, -0.01]),
            annual_target_return=0.01,
            periods_per_year=1,
        )

        assert result == pytest.approx(np.sqrt(0.02**2 / 2))

    def test_annualized_downside(self, returns):
        result = calculate_annualized_downside_deviation(returns)

        expected = np.sqrt((0.01**2 + 0.03**2) / 4) * np.sqrt(252)

        assert result == pytest.approx(expected)

    def test_multi_asset(self, return_matrix):
        result = calculate_downside_deviation(return_matrix)

        assert result["B"] == pytest.approx(2 * result["A"])

    def test_multi_asset_annualized(self, return_matrix):
        result = calculate_annualized_downside_deviation(return_matrix)

        assert result["B"] == pytest.approx(2 * result["A"])


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_volatility,
        calculate_annualized_volatility,
        calculate_downside_deviation,
        calculate_annualized_downside_deviation,
    ],
)
class TestInvalidRiskInputs:
    def test_insufficient_data(self, calculator):
        with pytest.raises(InsufficientDataError):
            calculator(pd.Series([0.01]))

    def test_missing_returns(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([0.01, np.nan]))

    def test_invalid_returns(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([0.01, -1.0]))

    def test_infinite_returns(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([0.01, np.inf]))

    def test_input_not_modified(self, calculator, returns):
        original = returns.copy(deep=True)

        calculator(returns)

        pd.testing.assert_series_equal(returns, original)


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_annualized_volatility,
        calculate_downside_deviation,
        calculate_annualized_downside_deviation,
    ],
)
@pytest.mark.parametrize("frequency", [0, -1, True, 2.5])
def test_invalid_frequency(calculator, frequency, returns):
    with pytest.raises(AnalyticsValidationError):
        calculator(
            returns,
            periods_per_year=frequency,
        )
