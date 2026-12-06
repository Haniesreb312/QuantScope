"""Numerical robustness and defensive validation tests."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.dependence import (
    calculate_covariance_matrix,
    calculate_portfolio_variance,
)
from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
    InsufficientDataError,
)
from quantscope.analytics.risk import calculate_volatility
from quantscope.analytics.tail_risk import (
    calculate_expected_shortfall,
    calculate_historical_var,
    calculate_parametric_var,
)


@pytest.fixture
def weights():
    return pd.Series(
        [0.6, 0.4],
        index=["A", "B"],
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [[0.04, 0.006], [0.006, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )


class TestPortfolioValidation:
    def test_invalid_weight_type(self, covariance):
        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                [0.6, 0.4],
                covariance,
            )

    def test_invalid_covariance_type(self, weights):
        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                np.array([[0.04, 0.006], [0.006, 0.09]]),
            )

    def test_empty_covariance(self, weights):
        with pytest.raises(InsufficientDataError):
            calculate_portfolio_variance(
                weights,
                pd.DataFrame(),
            )

    def test_duplicate_covariance_columns(self, weights, covariance):
        covariance.columns = ["A", "A"]

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_duplicate_covariance_index(self, weights, covariance):
        covariance.index = ["A", "A"]

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_missing_weight_label(self, weights, covariance):
        weights.index = ["A", None]

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_missing_covariance_label(self, weights, covariance):
        covariance.index = ["A", None]

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_inconsistent_covariance_labels(self, weights, covariance):
        covariance.index = ["B", "A"]

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    @pytest.mark.parametrize(
        "values",
        [
            ["0.6", "0.4"],
            [True, False],
            [0.6 + 1j, 0.4 - 1j],
        ],
    )
    def test_invalid_weight_dtype(self, covariance, values):
        weights = pd.Series(
            values,
            index=["A", "B"],
        )

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_invalid_covariance_dtype(self, weights, covariance):
        covariance = covariance.astype(str)

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_missing_weight_value(self, weights, covariance):
        weights.iloc[0] = np.nan

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_missing_covariance_value(self, weights, covariance):
        covariance.iloc[0, 0] = np.nan

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_zero_covariance(self, weights, covariance):
        covariance.iloc[:, :] = 0.0

        assert (
            calculate_portfolio_variance(
                weights,
                covariance,
            )
            == 0.0
        )

    def test_input_not_modified(self, weights, covariance):
        original_weights = weights.copy(deep=True)
        original_covariance = covariance.copy(deep=True)

        calculate_portfolio_variance(
            weights,
            covariance,
        )

        pd.testing.assert_series_equal(
            weights,
            original_weights,
        )

        pd.testing.assert_frame_equal(
            covariance,
            original_covariance,
        )


class TestNumericalRobustness:
    def test_eigenvalue_failure(self, weights, covariance):
        with (
            patch(
                "quantscope.analytics.dependence.np.linalg.eigvalsh",
                side_effect=np.linalg.LinAlgError("Failure"),
            ),
            pytest.raises(AnalyticsCalculationError),
        ):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_non_finite_eigenvalues(self, weights, covariance):
        with (
            patch(
                "quantscope.analytics.dependence.np.linalg.eigvalsh",
                return_value=np.array([np.nan, 0.1]),
            ),
            pytest.raises(AnalyticsCalculationError),
        ):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_covariance_overflow(self):
        returns = pd.DataFrame(
            {
                "A": [1e200, 1e201, 1e202],
                "B": [1e201, 1e202, 1e203],
            }
        )

        with (
            np.errstate(over="ignore", invalid="ignore"),
            pytest.raises(AnalyticsCalculationError),
        ):
            calculate_covariance_matrix(returns)

    def test_volatility_overflow(self):
        returns = pd.Series([1e200, 1e201, 1e202])

        with (
            np.errstate(over="ignore", invalid="ignore"),
            pytest.raises(AnalyticsCalculationError),
        ):
            calculate_volatility(returns)

    def test_parametric_var_overflow(self):
        returns = pd.Series([1e200, 1e201, 1e202])

        with (
            np.errstate(over="ignore", invalid="ignore"),
            pytest.raises(AnalyticsCalculationError),
        ):
            calculate_parametric_var(returns)

    def test_covariance_scale_invariance(self, weights, covariance):
        original = calculate_portfolio_variance(
            weights,
            covariance,
        )

        scaled = calculate_portfolio_variance(
            weights,
            covariance * 100,
        )

        assert scaled == pytest.approx(original * 100)

    def test_small_covariance_values(self, weights, covariance):
        result = calculate_portfolio_variance(
            weights,
            covariance * 1e-12,
        )

        expected = 0.03168 * 1e-12

        assert result == pytest.approx(
            expected,
            rel=1e-10,
            abs=0.0,
        )

    def test_small_negative_rounding_error(self):
        covariance = pd.DataFrame(
            [[1.0, -1.0 - 1e-12], [-1.0 - 1e-12, 1.0]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "B"],
        )

        result = calculate_portfolio_variance(
            weights,
            covariance,
        )

        assert result == 0.0


class TestTailRiskRobustness:
    def test_var_invariant_to_observation_order(self):
        original = pd.Series([-0.10, -0.05, 0.01, 0.02, 0.03])

        reordered = pd.Series([0.03, -0.05, 0.02, -0.10, 0.01])

        assert calculate_historical_var(original) == pytest.approx(
            calculate_historical_var(reordered)
        )

    def test_expected_shortfall_order_invariance(self):
        original = pd.Series([-0.10, -0.05, 0.01, 0.02, 0.03])

        reordered = pd.Series([0.03, -0.05, 0.02, -0.10, 0.01])

        assert calculate_expected_shortfall(original) == pytest.approx(
            calculate_expected_shortfall(reordered)
        )

    def test_expected_shortfall_all_gains(self):
        returns = pd.Series([0.01, 0.02, 0.03])

        assert calculate_expected_shortfall(returns) == pytest.approx(-0.01)
