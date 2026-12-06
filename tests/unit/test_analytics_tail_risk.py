"""Mathematical tests for historical and parametric tail risk."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import (
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.tail_risk import (
    calculate_expected_shortfall,
    calculate_historical_var,
    calculate_parametric_expected_shortfall,
    calculate_parametric_var,
)


@pytest.fixture
def returns():
    return pd.Series(
        [-0.10, -0.05, 0.0, 0.02, 0.05],
        name="TEST",
    )


@pytest.fixture
def return_matrix(returns):
    return pd.DataFrame(
        {
            "A": returns,
            "B": returns * 2,
        }
    )


class TestHistoricalVaR:
    def test_known_quantile(self, returns):
        result = calculate_historical_var(
            returns,
            confidence_level=0.80,
        )

        assert result == pytest.approx(0.05)

    def test_high_confidence(self, returns):
        result = calculate_historical_var(
            returns,
            confidence_level=0.95,
        )

        assert result == pytest.approx(0.10)

    def test_multi_asset(self, return_matrix):
        result = calculate_historical_var(
            return_matrix,
            confidence_level=0.80,
        )

        np.testing.assert_allclose(result, [0.05, 0.10])

        assert result.index.equals(return_matrix.columns)

    def test_all_positive_returns(self):
        result = calculate_historical_var(pd.Series([0.01, 0.02, 0.03]))

        assert result == pytest.approx(-0.01)

    def test_constant_returns(self):
        result = calculate_historical_var(pd.Series([-0.02] * 10))

        assert result == pytest.approx(0.02)


class TestExpectedShortfall:
    def test_exact_tail(self, returns):
        result = calculate_expected_shortfall(
            returns,
            confidence_level=0.60,
        )

        assert result == pytest.approx(0.075)

    def test_fractional_tail(self, returns):
        result = calculate_expected_shortfall(
            returns,
            confidence_level=0.70,
        )

        expected = (0.10 + 0.5 * 0.05) / 1.5

        assert result == pytest.approx(expected)

    def test_tail_smaller_than_one_observation(self, returns):
        result = calculate_expected_shortfall(
            returns,
            confidence_level=0.99,
        )

        assert result == pytest.approx(0.10)

    def test_multi_asset(self, return_matrix):
        result = calculate_expected_shortfall(
            return_matrix,
            confidence_level=0.60,
        )

        np.testing.assert_allclose(
            result,
            [0.075, 0.15],
        )

    def test_expected_shortfall_not_below_var(self, returns):
        for confidence in [0.50, 0.75, 0.95, 0.99]:
            var = calculate_historical_var(
                returns,
                confidence,
            )

            es = calculate_expected_shortfall(
                returns,
                confidence,
            )

            assert es >= var - 1e-12

    def test_tied_losses(self):
        returns = pd.Series([-0.10, -0.10, 0.0, 0.05])

        result = calculate_expected_shortfall(
            returns,
            confidence_level=0.75,
        )

        assert result == pytest.approx(0.10)


class TestParametricVaR:
    def test_known_normal_quantile(self):
        returns = pd.Series([-0.01, 0.01])

        expected = np.sqrt(0.0002) * 1.6448536269514722

        result = calculate_parametric_var(returns)

        assert result == pytest.approx(expected)

    def test_constant_negative_returns(self):
        result = calculate_parametric_var(pd.Series([-0.02, -0.02]))

        assert result == pytest.approx(0.02)

    def test_multi_asset(self, return_matrix):
        result = calculate_parametric_var(return_matrix)

        assert result["B"] == pytest.approx(2 * result["A"])

    def test_higher_confidence(self, returns):
        assert calculate_parametric_var(returns, 0.99) > calculate_parametric_var(returns, 0.95)


class TestParametricExpectedShortfall:
    def test_known_normal_tail(self):
        returns = pd.Series([-0.01, 0.01])

        expected = np.sqrt(0.0002) * 2.0627128075

        result = calculate_parametric_expected_shortfall(returns)

        assert result == pytest.approx(expected)

    def test_constant_returns(self):
        result = calculate_parametric_expected_shortfall(pd.Series([-0.02, -0.02]))

        assert result == pytest.approx(0.02)

    def test_multi_asset(self, return_matrix):
        result = calculate_parametric_expected_shortfall(return_matrix)

        assert result["B"] == pytest.approx(2 * result["A"])

    def test_expected_shortfall_above_var(self, returns):
        var = calculate_parametric_var(returns)

        es = calculate_parametric_expected_shortfall(returns)

        assert es > var


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_historical_var,
        calculate_parametric_var,
        calculate_expected_shortfall,
        calculate_parametric_expected_shortfall,
    ],
)
class TestInvalidTailRiskInputs:
    @pytest.mark.parametrize(
        "confidence",
        [0, 1, -0.5, 1.5, np.nan, np.inf, True, "0.95", None],
    )
    def test_invalid_confidence(
        self,
        calculator,
        confidence,
        returns,
    ):
        with pytest.raises(AnalyticsValidationError):
            calculator(returns, confidence)

    def test_insufficient_data(self, calculator):
        with pytest.raises(InsufficientDataError):
            calculator(pd.Series([0.01]))

    def test_invalid_returns(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([0.01, -1.0]))

    def test_missing_returns(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([0.01, np.nan]))

    def test_input_not_modified(self, calculator, returns):
        original = returns.copy(deep=True)

        calculator(returns)

        pd.testing.assert_series_equal(returns, original)
