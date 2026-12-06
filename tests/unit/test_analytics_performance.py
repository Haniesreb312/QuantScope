"""Mathematical tests for annualized financial performance."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.performance import (
    calculate_annualized_arithmetic_return,
    calculate_annualized_return,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    convert_annual_risk_free_rate,
)


@pytest.fixture
def returns():
    return pd.Series([0.10, -0.05, 0.02, -0.01])


@pytest.fixture
def return_matrix(returns):
    return pd.DataFrame(
        {
            "A": returns,
            "B": [0.05, -0.02, 0.04, -0.03],
        }
    )


class TestAnnualizedReturn:
    def test_constant_returns(self):
        result = calculate_annualized_return(pd.Series([0.01] * 252))

        assert result == pytest.approx(1.01**252 - 1)

    def test_known_compounding(self):
        result = calculate_annualized_return(
            pd.Series([0.20, -0.10]),
            periods_per_year=2,
        )

        assert result == pytest.approx(0.08)

    def test_negative_returns(self):
        result = calculate_annualized_return(
            pd.Series([-0.10, -0.10]),
            periods_per_year=2,
        )

        assert result == pytest.approx(-0.19)

    def test_zero_returns(self):
        assert calculate_annualized_return(pd.Series([0.0, 0.0])) == pytest.approx(0.0)

    def test_custom_frequency(self):
        result = calculate_annualized_return(
            pd.Series([0.01] * 12),
            periods_per_year=12,
        )

        assert result == pytest.approx(1.01**12 - 1)

    def test_single_observation(self):
        result = calculate_annualized_return(
            pd.Series([0.01]),
            periods_per_year=12,
        )

        assert result == pytest.approx(1.01**12 - 1)

    def test_multi_asset(self, return_matrix):
        result = calculate_annualized_return(
            return_matrix,
            periods_per_year=4,
        )

        expected = np.prod(1 + return_matrix.to_numpy(), axis=0) - 1

        assert isinstance(result, pd.Series)
        assert result.index.equals(return_matrix.columns)

        np.testing.assert_allclose(result, expected)

    def test_overflow(self):
        with pytest.raises(AnalyticsCalculationError):
            calculate_annualized_return(pd.Series([1e100]))


class TestArithmeticReturn:
    def test_known_result(self):
        result = calculate_annualized_arithmetic_return(
            pd.Series([0.02, -0.01, 0.03]),
            periods_per_year=12,
        )

        assert result == pytest.approx(0.16)

    def test_zero_returns(self):
        result = calculate_annualized_arithmetic_return(pd.Series([0.0, 0.0]))

        assert result == 0.0

    def test_negative_returns(self):
        result = calculate_annualized_arithmetic_return(
            pd.Series([-0.01, -0.02]),
            periods_per_year=12,
        )

        assert result == pytest.approx(-0.18)

    def test_multi_asset(self, return_matrix):
        result = calculate_annualized_arithmetic_return(
            return_matrix,
            periods_per_year=12,
        )

        np.testing.assert_allclose(
            result,
            [0.18, 0.12],
        )


class TestRiskFreeRate:
    def test_zero_rate(self):
        assert convert_annual_risk_free_rate(0.0) == 0.0

    def test_positive_rate(self):
        result = convert_annual_risk_free_rate(0.05)

        assert (1 + result) ** 252 == pytest.approx(1.05)

    def test_negative_rate(self):
        result = convert_annual_risk_free_rate(-0.02)

        assert (1 + result) ** 252 == pytest.approx(0.98)

    def test_custom_frequency(self):
        result = convert_annual_risk_free_rate(
            0.12,
            periods_per_year=12,
        )

        assert (1 + result) ** 12 == pytest.approx(1.12)

    @pytest.mark.parametrize(
        "rate",
        [-1.0, -2.0, np.nan, np.inf, -np.inf, True, "0.05", None],
    )
    def test_invalid_rate(self, rate):
        with pytest.raises(AnalyticsValidationError):
            convert_annual_risk_free_rate(rate)


class TestSharpeRatio:
    def test_known_result(self):
        returns = pd.Series([0.01, 0.03])

        expected = (0.02 / np.sqrt(0.0002)) * np.sqrt(252)

        assert calculate_sharpe_ratio(returns) == pytest.approx(expected)

    def test_zero_mean(self):
        result = calculate_sharpe_ratio(pd.Series([-0.01, 0.01]))

        assert result == pytest.approx(0.0)

    def test_negative_sharpe(self):
        result = calculate_sharpe_ratio(pd.Series([-0.03, -0.01]))

        assert result < 0

    def test_nonzero_risk_free_rate(self):
        returns = pd.Series([0.02, 0.04])

        result = calculate_sharpe_ratio(
            returns,
            annual_risk_free_rate=0.01,
            periods_per_year=1,
        )

        expected = 0.02 / np.sqrt(0.0002)

        assert result == pytest.approx(expected)

    def test_multi_asset(self, return_matrix):
        result = calculate_sharpe_ratio(return_matrix)

        expected = np.array(
            [
                calculate_sharpe_ratio(return_matrix["A"]),
                calculate_sharpe_ratio(return_matrix["B"]),
            ]
        )

        np.testing.assert_allclose(result, expected)

    def test_zero_volatility(self):
        with pytest.raises(AnalyticsCalculationError):
            calculate_sharpe_ratio(pd.Series([0.01, 0.01]))

    def test_insufficient_data(self):
        with pytest.raises(InsufficientDataError):
            calculate_sharpe_ratio(pd.Series([0.01]))


class TestSortinoRatio:
    def test_known_result(self):
        returns = pd.Series([0.10, -0.05])

        expected = (0.025 / np.sqrt(0.05**2 / 2)) * np.sqrt(252)

        assert calculate_sortino_ratio(returns) == pytest.approx(expected)

    def test_negative_sortino(self):
        result = calculate_sortino_ratio(pd.Series([-0.02, -0.04]))

        assert result < 0

    def test_zero_mean(self):
        result = calculate_sortino_ratio(pd.Series([-0.01, 0.01]))

        assert result == pytest.approx(0.0)

    def test_no_downside(self):
        with pytest.raises(AnalyticsCalculationError):
            calculate_sortino_ratio(pd.Series([0.01, 0.02]))

    def test_nonzero_target(self):
        result = calculate_sortino_ratio(
            pd.Series([0.03, -0.01]),
            annual_risk_free_rate=0.01,
            periods_per_year=1,
        )

        assert result == pytest.approx(0.0, abs=1e-12)

    def test_multi_asset(self, return_matrix):
        result = calculate_sortino_ratio(return_matrix)

        expected = [
            calculate_sortino_ratio(return_matrix["A"]),
            calculate_sortino_ratio(return_matrix["B"]),
        ]

        np.testing.assert_allclose(result, expected)

    def test_insufficient_data(self):
        with pytest.raises(InsufficientDataError):
            calculate_sortino_ratio(pd.Series([0.01]))


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_annualized_return,
        calculate_annualized_arithmetic_return,
        calculate_sharpe_ratio,
        calculate_sortino_ratio,
    ],
)
@pytest.mark.parametrize(
    "frequency",
    [0, -1, 2.5, True, "252"],
)
def test_invalid_annualization_frequency(
    calculator,
    frequency,
    returns,
):
    with pytest.raises(AnalyticsValidationError):
        calculator(
            returns,
            periods_per_year=frequency,
        )


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_annualized_return,
        calculate_annualized_arithmetic_return,
        calculate_sharpe_ratio,
        calculate_sortino_ratio,
    ],
)
def test_invalid_returns(calculator):
    with pytest.raises(AnalyticsValidationError):
        calculator(pd.Series([0.1, -1.0]))
