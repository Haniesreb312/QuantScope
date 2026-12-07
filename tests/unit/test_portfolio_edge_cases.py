"""Numerical edge-case tests for portfolio analytics."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from quantscope.analytics.exceptions import AnalyticsCalculationError
from quantscope.portfolio.exceptions import (
    PortfolioCalculationError,
    PortfolioOptimizationError,
    PortfolioValidationError,
)
from quantscope.portfolio.expected_returns import (
    calculate_expected_excess_return,
    calculate_expected_portfolio_return,
)
from quantscope.portfolio.frontier import generate_efficient_frontier
from quantscope.portfolio.optimization import (
    optimize_maximum_sharpe,
    optimize_minimum_variance,
    validate_covariance_matrix,
)
from quantscope.portfolio.performance import analyze_portfolio_performance
from quantscope.portfolio.returns import (
    calculate_buy_and_hold_wealth,
    calculate_portfolio_wealth,
)
from quantscope.portfolio.risk_contribution import analyze_risk_contributions
from quantscope.portfolio.service import PortfolioConfig, analyze_portfolio


@pytest.fixture
def weights():
    return pd.Series(
        [0.6, 0.4],
        index=["A", "B"],
    )


@pytest.fixture
def estimates():
    return pd.Series(
        [0.10, 0.20],
        index=["A", "B"],
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [[0.04, 0.006], [0.006, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100.0, 110.0, 105.0, 120.0],
            "B": [100.0, 95.0, 105.0, 110.0],
        }
    )


class TestNumericalStability:
    def test_tiny_covariance(self, estimates, covariance):
        original = optimize_minimum_variance(
            estimates,
            covariance,
        )

        scaled = optimize_minimum_variance(
            estimates,
            covariance * 1e-20,
        )

        np.testing.assert_allclose(
            original.weights,
            scaled.weights,
            atol=1e-6,
        )

        assert scaled.volatility == pytest.approx(
            original.volatility * 1e-10,
            rel=1e-6,
            abs=0.0,
        )

    def test_large_covariance(self, estimates, covariance):
        original = optimize_minimum_variance(
            estimates,
            covariance,
        )

        scaled = optimize_minimum_variance(
            estimates,
            covariance * 1e20,
        )

        np.testing.assert_allclose(
            original.weights,
            scaled.weights,
            atol=1e-6,
        )

    def test_singular_minimum_variance(self, estimates):
        covariance = pd.DataFrame(
            [[0.04, 0.04], [0.04, 0.04]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        result = optimize_minimum_variance(
            estimates,
            covariance,
        )

        assert result.variance == pytest.approx(0.04)
        assert result.weights.sum() == pytest.approx(1.0)

    def test_perfect_negative_correlation(self, estimates):
        covariance = pd.DataFrame(
            [[0.04, -0.04], [-0.04, 0.04]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        result = optimize_minimum_variance(
            estimates,
            covariance,
        )

        assert result.volatility == pytest.approx(
            0.0,
            abs=1e-8,
        )

        np.testing.assert_allclose(
            result.weights,
            [0.5, 0.5],
            atol=1e-6,
        )

    def test_nonfinite_eigenvalues(self, covariance):
        with (
            patch(
                "quantscope.portfolio.optimization.np.linalg.eigvalsh",
                return_value=np.array([np.nan, 0.1]),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            validate_covariance_matrix(covariance)

    def test_rounding_asymmetry(self, covariance):
        covariance.iloc[0, 1] += 1e-13

        result = validate_covariance_matrix(covariance)

        np.testing.assert_allclose(
            result,
            result.T,
            atol=0.0,
            rtol=0.0,
        )

    def test_nearly_singular_sharpe_rejected(self, estimates):
        covariance = pd.DataFrame(
            [[1.0, 1.0 - 1e-14], [1.0 - 1e-14, 1.0]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        with pytest.raises(PortfolioOptimizationError):
            optimize_maximum_sharpe(
                estimates,
                covariance,
            )


class TestInvalidOptimizerOutput:
    @pytest.mark.parametrize(
        "values",
        [
            [1.0],
            [np.nan, 0.5],
            [np.inf, 0.5],
            [-0.1, 1.1],
            [1.1, -0.1],
            [0.3, 0.3],
        ],
    )
    def test_invalid_minimum_variance_result(
        self,
        estimates,
        covariance,
        values,
    ):
        with (
            patch(
                "quantscope.portfolio.optimization.minimize",
                return_value=OptimizeResult(
                    success=True,
                    x=np.array(values),
                    nit=1,
                ),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            optimize_minimum_variance(
                estimates,
                covariance,
            )

    @pytest.mark.parametrize(
        "values",
        [
            [0.0, 0.0],
            [np.nan, 0.5],
            [-1.0, -1.0],
            [0.1, 0.1],
        ],
    )
    def test_invalid_sharpe_transformation(
        self,
        estimates,
        covariance,
        values,
    ):
        with (
            patch(
                "quantscope.portfolio.optimization.minimize",
                return_value=OptimizeResult(
                    success=True,
                    x=np.array(values),
                    nit=1,
                ),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            optimize_maximum_sharpe(
                estimates,
                covariance,
            )


class TestNumericalOverflow:
    def test_expected_return_overflow(self):
        weights = pd.Series(
            [0.5, 0.5 + 5e-11],
            index=["A", "B"],
        )

        estimates = pd.Series(
            [np.finfo(float).max] * 2,
            index=["A", "B"],
        )

        with pytest.raises(PortfolioCalculationError):
            calculate_expected_portfolio_return(
                weights,
                estimates,
            )

    def test_expected_excess_return_overflow(self):
        weights = pd.Series([1.0], index=["A"])

        estimates = pd.Series(
            [-1e308],
            index=["A"],
        )

        with pytest.raises(PortfolioCalculationError):
            calculate_expected_excess_return(
                weights,
                estimates,
                annual_risk_free_rate=1e308,
            )

    def test_wealth_overflow(self):
        with pytest.raises(PortfolioCalculationError):
            calculate_portfolio_wealth(
                pd.Series([2.0]),
                initial_capital=1e308,
            )

    def test_buy_and_hold_overflow(self):
        prices = pd.DataFrame({"A": [1.0, 10.0]})

        weights = pd.Series(
            [1.0],
            index=["A"],
        )

        with pytest.raises(PortfolioCalculationError):
            calculate_buy_and_hold_wealth(
                prices,
                weights,
                initial_capital=1e308,
            )


class TestDegeneratePortfolios:
    def test_zero_risk_decomposition(self):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "B"],
        )

        covariance = pd.DataFrame(
            [[0.04, -0.04], [-0.04, 0.04]],
            index=["A", "B"],
            columns=["A", "B"],
        )

        result = analyze_risk_contributions(
            weights,
            covariance,
        )

        assert result.portfolio_volatility == 0.0
        assert result.diversification_ratio is None

        assert result.contributions["component_risk_contribution"].isna().all()

    def test_negative_returns_frontier(self, covariance):
        estimates = pd.Series(
            [-0.20, -0.10],
            index=["A", "B"],
        )

        result = generate_efficient_frontier(
            estimates,
            covariance,
            num_points=5,
        )

        assert result.point_count == 5
        assert (result.points["sharpe_ratio"] < 0.0).all()

    def test_all_negative_returns_performance(self):
        prices = pd.DataFrame({"A": [100.0, 90.0, 85.0, 80.0]})

        result = analyze_portfolio_performance(
            prices,
            pd.Series([1.0], index=["A"]),
        )

        assert result.total_return == pytest.approx(-0.2)
        assert result.max_drawdown == pytest.approx(-0.2)
        assert result.sharpe_ratio < 0.0
        assert result.sortino_ratio < 0.0

    def test_multiindex_wealth_prices(self, weights, prices):
        prices.index = pd.MultiIndex.from_arrays(
            [
                np.arange(len(prices)),
                np.zeros(len(prices)),
            ]
        )

        with pytest.raises(PortfolioValidationError):
            calculate_buy_and_hold_wealth(
                prices,
                weights,
            )

    def test_multiindex_performance_prices(self, weights, prices):
        prices.index = pd.MultiIndex.from_arrays(
            [
                np.arange(len(prices)),
                np.zeros(len(prices)),
            ]
        )

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
            )


class TestServiceErrorHandling:
    def test_covariance_calculation_failure(self, prices):
        with (
            patch(
                "quantscope.portfolio.service.calculate_annualized_covariance_matrix",
                side_effect=AnalyticsCalculationError("Numerical covariance failure."),
            ),
            pytest.raises(PortfolioCalculationError),
        ):
            analyze_portfolio(
                prices,
                PortfolioConfig(include_frontier=False),
            )

    def test_performance_calculation_failure(
        self,
        prices,
        weights,
    ):
        with (
            patch(
                "quantscope.portfolio.performance.calculate_volatility",
                side_effect=AnalyticsCalculationError("Numerical volatility failure."),
            ),
            pytest.raises(PortfolioCalculationError),
        ):
            analyze_portfolio_performance(
                prices,
                weights,
            )

    def test_repeated_analysis_is_consistent(self, prices):
        config = PortfolioConfig(
            method="minimum_variance",
            frontier_points=5,
        )

        first = analyze_portfolio(prices, config)
        second = analyze_portfolio(prices, config)

        pd.testing.assert_series_equal(
            first.weights,
            second.weights,
        )

        pd.testing.assert_frame_equal(
            first.frontier.points,
            second.frontier.points,
        )

        pd.testing.assert_frame_equal(
            first.asset_summary,
            second.asset_summary,
        )
