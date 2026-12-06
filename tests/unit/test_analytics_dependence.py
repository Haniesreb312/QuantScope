"""Mathematical tests for financial dependence calculations."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
    calculate_correlation_matrix,
    calculate_covariance_matrix,
    calculate_portfolio_variance,
    calculate_portfolio_volatility,
    calculate_rolling_correlation,
)
from quantscope.analytics.exceptions import (
    AnalyticsCalculationError,
    AnalyticsValidationError,
    InsufficientDataError,
)


@pytest.fixture
def returns():
    return pd.DataFrame(
        {
            "A": [-0.02, -0.01, 0.01, 0.02],
            "B": [-0.04, -0.02, 0.02, 0.04],
            "C": [0.02, 0.01, -0.01, -0.02],
        }
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [[0.04, 0.006], [0.006, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )


@pytest.fixture
def weights():
    return pd.Series(
        [0.6, 0.4],
        index=["A", "B"],
    )


class TestCovariance:
    def test_known_covariance(self, returns):
        variance = 0.001 / 3

        expected = variance * np.array(
            [
                [1, 2, -1],
                [2, 4, -2],
                [-1, -2, 1],
            ]
        )

        result = calculate_covariance_matrix(returns)

        np.testing.assert_allclose(
            result,
            expected,
            atol=1e-12,
        )

    def test_symmetric(self, returns):
        result = calculate_covariance_matrix(returns)

        np.testing.assert_allclose(
            result,
            result.T,
            atol=1e-12,
        )

    def test_positive_semidefinite(self, returns):
        result = calculate_covariance_matrix(returns)

        assert (np.linalg.eigvalsh(result.to_numpy()) >= -1e-12).all()

    def test_labels_preserved(self, returns):
        result = calculate_covariance_matrix(returns)

        assert result.index.equals(returns.columns)
        assert result.columns.equals(returns.columns)

    def test_numpy_consistency(self, returns):
        result = calculate_covariance_matrix(returns)

        expected = np.cov(
            returns.to_numpy(),
            rowvar=False,
            ddof=1,
        )

        np.testing.assert_allclose(result, expected)

    def test_annualized_covariance(self, returns):
        result = calculate_annualized_covariance_matrix(returns)

        expected = calculate_covariance_matrix(returns) * 252

        np.testing.assert_allclose(result, expected)

    def test_custom_frequency(self, returns):
        result = calculate_annualized_covariance_matrix(
            returns,
            periods_per_year=12,
        )

        expected = calculate_covariance_matrix(returns) * 12

        np.testing.assert_allclose(result, expected)

    def test_constant_returns(self):
        returns = pd.DataFrame({"A": [0.0, 0.0, 0.0]})

        result = calculate_covariance_matrix(returns)

        assert result.iloc[0, 0] == 0.0

    @pytest.mark.parametrize(
        "frequency",
        [0, -1, True, 2.5],
    )
    def test_invalid_frequency(self, returns, frequency):
        with pytest.raises(AnalyticsValidationError):
            calculate_annualized_covariance_matrix(
                returns,
                periods_per_year=frequency,
            )


class TestCorrelation:
    @pytest.mark.parametrize(
        "method",
        ["pearson", "spearman"],
    )
    def test_known_correlations(self, returns, method):
        result = calculate_correlation_matrix(
            returns,
            method,
        )

        expected = [
            [1, 1, -1],
            [1, 1, -1],
            [-1, -1, 1],
        ]

        np.testing.assert_allclose(
            result,
            expected,
            atol=1e-12,
        )

    def test_uncorrelated_assets(self):
        returns = pd.DataFrame(
            {
                "A": [-0.01, -0.01, 0.01, 0.01],
                "B": [-0.01, 0.01, -0.01, 0.01],
            }
        )

        result = calculate_correlation_matrix(returns)

        assert result.loc["A", "B"] == pytest.approx(
            0.0,
            abs=1e-12,
        )

    def test_spearman_monotonic_relationship(self):
        returns = pd.DataFrame(
            {
                "A": [0.01, 0.02, 0.03, 0.04],
                "B": [0.01, 0.04, 0.09, 0.16],
            }
        )

        result = calculate_correlation_matrix(
            returns,
            method="spearman",
        )

        assert result.loc["A", "B"] == pytest.approx(1.0)

    def test_unit_diagonal(self, returns):
        result = calculate_correlation_matrix(returns)

        np.testing.assert_allclose(
            np.diag(result),
            np.ones(3),
        )

    def test_correlation_bounds(self, returns):
        result = calculate_correlation_matrix(returns)

        assert (np.abs(result.to_numpy()) <= 1 + 1e-12).all()

    def test_invalid_method(self, returns):
        with pytest.raises(AnalyticsValidationError):
            calculate_correlation_matrix(
                returns,
                method="unsupported",
            )

    def test_constant_returns(self):
        returns = pd.DataFrame(
            {
                "A": [0.01, 0.01, 0.01],
                "B": [0.01, 0.02, 0.03],
            }
        )

        with pytest.raises(AnalyticsCalculationError):
            calculate_correlation_matrix(returns)


class TestRollingCorrelation:
    def test_positive_correlation(self, returns):
        result = calculate_rolling_correlation(
            returns["A"],
            returns["B"],
            window=3,
        )

        assert result.iloc[:2].isna().all()

        np.testing.assert_allclose(
            result.dropna(),
            [1.0, 1.0],
            atol=1e-12,
        )

    def test_negative_correlation(self, returns):
        result = calculate_rolling_correlation(
            returns["A"],
            returns["C"],
            window=3,
        )

        np.testing.assert_allclose(
            result.dropna(),
            [-1.0, -1.0],
            atol=1e-12,
        )

    def test_full_length_window(self, returns):
        result = calculate_rolling_correlation(
            returns["A"],
            returns["B"],
            window=4,
        )

        assert result.notna().sum() == 1
        assert result.iloc[-1] == pytest.approx(1.0)

    def test_index_preserved(self, returns):
        result = calculate_rolling_correlation(
            returns["A"],
            returns["B"],
            window=2,
        )

        assert result.index.equals(returns.index)

    def test_constant_window(self):
        first = pd.Series([0.0, 0.0, 0.01])
        second = pd.Series([0.01, 0.02, 0.03])

        result = calculate_rolling_correlation(
            first,
            second,
            window=2,
        )

        assert pd.isna(result.iloc[1])
        assert result.iloc[2] == pytest.approx(1.0)

    def test_misaligned_indices(self, returns):
        second = returns["B"].copy()
        second.index = [1, 2, 3, 4]

        with pytest.raises(AnalyticsValidationError):
            calculate_rolling_correlation(
                returns["A"],
                second,
                window=2,
            )

    @pytest.mark.parametrize(
        "window",
        [0, 1, -1, True, 2.5],
    )
    def test_invalid_window(self, returns, window):
        with pytest.raises(AnalyticsValidationError):
            calculate_rolling_correlation(
                returns["A"],
                returns["B"],
                window,
            )

    def test_insufficient_observations(self, returns):
        with pytest.raises(InsufficientDataError):
            calculate_rolling_correlation(
                returns["A"],
                returns["B"],
                window=10,
            )

    def test_invalid_input_type(self, returns):
        with pytest.raises(AnalyticsValidationError):
            calculate_rolling_correlation(
                returns,
                returns["B"],
                window=2,
            )


class TestPortfolioVariance:
    def test_known_variance(self, weights, covariance):
        result = calculate_portfolio_variance(
            weights,
            covariance,
        )

        expected = 0.6**2 * 0.04 + 0.4**2 * 0.09 + 2 * 0.6 * 0.4 * 0.006

        assert result == pytest.approx(expected)

    def test_known_volatility(self, weights, covariance):
        result = calculate_portfolio_volatility(
            weights,
            covariance,
        )

        assert result == pytest.approx(np.sqrt(0.03168))

    def test_weight_order_alignment(self, weights, covariance):
        reversed_weights = weights.iloc[::-1]

        result = calculate_portfolio_variance(
            reversed_weights,
            covariance,
        )

        assert result == pytest.approx(0.03168)

    def test_single_asset(self):
        weights = pd.Series([1.0], index=["A"])

        covariance = pd.DataFrame(
            [[0.04]],
            index=["A"],
            columns=["A"],
        )

        assert calculate_portfolio_volatility(
            weights,
            covariance,
        ) == pytest.approx(0.20)

    def test_short_position(self, covariance):
        weights = pd.Series(
            [1.2, -0.2],
            index=["A", "B"],
        )

        expected = 1.2**2 * 0.04 + (-0.2) ** 2 * 0.09 + 2 * 1.2 * (-0.2) * 0.006

        assert calculate_portfolio_variance(
            weights,
            covariance,
        ) == pytest.approx(expected)

    def test_perfect_negative_correlation(self):
        covariance = pd.DataFrame(
            [[0.04, -0.04], [-0.04, 0.04]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "B"],
        )

        assert calculate_portfolio_variance(
            weights,
            covariance,
        ) == pytest.approx(0.0)

    def test_invalid_weight_sum(self, covariance):
        weights = pd.Series(
            [0.5, 0.3],
            index=["A", "B"],
        )

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_unknown_asset(self, covariance):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "C"],
        )

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_asymmetric_covariance(self, weights, covariance):
        covariance.loc["A", "B"] = 0.10

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_non_psd_covariance(self, weights, covariance):
        covariance.loc["A", "B"] = 0.20
        covariance.loc["B", "A"] = 0.20

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_non_finite_weights(self, weights, covariance):
        weights.iloc[0] = np.inf

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_non_finite_covariance(self, weights, covariance):
        covariance.iloc[0, 0] = np.inf

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_duplicate_weights(self, covariance):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "A"],
        )

        with pytest.raises(AnalyticsValidationError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )

    def test_empty_weights(self, covariance):
        weights = pd.Series([], dtype="float64")

        with pytest.raises(InsufficientDataError):
            calculate_portfolio_variance(
                weights,
                covariance,
            )


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_covariance_matrix,
        calculate_annualized_covariance_matrix,
        calculate_correlation_matrix,
    ],
)
class TestInvalidMatrixInputs:
    def test_series_rejected(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.Series([0.01, 0.02]))

    def test_insufficient_data(self, calculator):
        with pytest.raises(InsufficientDataError):
            calculator(pd.DataFrame({"A": [0.01]}))

    def test_missing_data(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.DataFrame({"A": [0.01, np.nan]}))

    def test_invalid_returns(self, calculator):
        with pytest.raises(AnalyticsValidationError):
            calculator(pd.DataFrame({"A": [0.01, -1.0]}))

    def test_input_not_modified(self, calculator, returns):
        original = returns.copy(deep=True)

        calculator(returns)

        pd.testing.assert_frame_equal(
            returns,
            original,
        )
