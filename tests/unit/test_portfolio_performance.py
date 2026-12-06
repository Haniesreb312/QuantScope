"""Tests for portfolio-level performance and risk analytics."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
    calculate_portfolio_volatility,
)
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.performance import (
    PortfolioPerformanceResult,
    analyze_portfolio_performance,
)


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [100.0, 120.0, 96.0],
            "B": [100.0, 100.0, 100.0],
        },
        index=pd.date_range(
            "2024-01-02",
            periods=3,
        ),
    )


@pytest.fixture
def weights():
    return pd.Series(
        [0.5, 0.5],
        index=["A", "B"],
    )


class TestPortfolioPerformance:
    def test_result_type(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert isinstance(
            result,
            PortfolioPerformanceResult,
        )

    def test_default_strategy(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.strategy == "constant_weight"

    def test_asset_count(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.asset_count == 2

    def test_observation_count(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.observation_count == 2

    def test_constant_weight_returns(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        np.testing.assert_allclose(
            result.returns,
            [0.1, -0.1],
        )

    def test_constant_weight_wealth(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        np.testing.assert_allclose(
            result.wealth,
            [10000.0, 11000.0, 9900.0],
        )

    def test_constant_weight_total_return(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.total_return == pytest.approx(-0.01)

    def test_buy_and_hold_wealth(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
            strategy="buy_and_hold",
        )

        np.testing.assert_allclose(
            result.wealth,
            [10000.0, 11000.0, 9800.0],
        )

    def test_buy_and_hold_total_return(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
            strategy="buy_and_hold",
        )

        assert result.total_return == pytest.approx(-0.02)

    @pytest.mark.parametrize(
        "strategy",
        ["constant_weight", "buy_and_hold"],
    )
    def test_wealth_index_preserved(self, prices, weights, strategy):
        result = analyze_portfolio_performance(
            prices,
            weights,
            strategy=strategy,
        )

        pd.testing.assert_index_equal(
            result.wealth.index,
            prices.index,
        )

    @pytest.mark.parametrize(
        "strategy",
        ["constant_weight", "buy_and_hold"],
    )
    def test_return_index_preserved(self, prices, weights, strategy):
        result = analyze_portfolio_performance(
            prices,
            weights,
            strategy=strategy,
        )

        pd.testing.assert_index_equal(
            result.returns.index,
            prices.index[1:],
        )

    def test_cumulative_return_consistency(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.total_return == pytest.approx(result.cumulative_returns.iloc[-1])

    def test_known_volatility(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        expected = np.std(
            [0.1, -0.1],
            ddof=1,
        ) * np.sqrt(252)

        assert result.annualized_volatility == pytest.approx(expected)

    def test_covariance_consistency(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        asset_returns = calculate_simple_returns(prices)

        covariance = calculate_annualized_covariance_matrix(asset_returns)

        expected = calculate_portfolio_volatility(
            weights,
            covariance,
        )

        assert result.annualized_volatility == pytest.approx(expected)

    def test_known_drawdown(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.max_drawdown == pytest.approx(-0.1)

        assert result.current_drawdown == pytest.approx(-0.1)

        assert result.max_drawdown_duration == 1

    def test_first_period_loss_included(self):
        prices = pd.DataFrame({"A": [100.0, 80.0, 90.0]})

        weights = pd.Series(
            [1.0],
            index=["A"],
        )

        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.max_drawdown == pytest.approx(-0.2)

        assert result.max_drawdown_duration == 2

    def test_custom_capital(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
            initial_capital=25000.0,
        )

        assert result.initial_capital == 25000.0

        assert result.final_wealth == pytest.approx(24750.0)

    def test_custom_frequency(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
            periods_per_year=12,
        )

        expected = np.sqrt(0.99) ** 12 - 1.0

        assert result.annualized_return == pytest.approx(expected)

        assert result.periods_per_year == 12

    def test_custom_risk_free_rate(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
            annual_risk_free_rate=0.03,
        )

        assert result.annual_risk_free_rate == 0.03

        assert result.sharpe_ratio < 0.0

    def test_custom_confidence(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
            confidence_level=0.99,
        )

        assert result.confidence_level == 0.99

    def test_constant_prices(self):
        prices = pd.DataFrame({"A": [100.0, 100.0, 100.0]})

        result = analyze_portfolio_performance(
            prices,
            pd.Series([1.0], index=["A"]),
        )

        assert result.total_return == 0.0
        assert result.annualized_volatility == 0.0
        assert result.sharpe_ratio is None
        assert result.sortino_ratio is None
        assert result.max_drawdown == 0.0

    def test_all_positive_returns(self):
        prices = pd.DataFrame({"A": [100.0, 110.0, 132.0]})

        result = analyze_portfolio_performance(
            prices,
            pd.Series([1.0], index=["A"]),
        )

        assert result.sharpe_ratio is not None
        assert result.sortino_ratio is None
        assert result.max_drawdown == 0.0

    def test_historical_var(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.historical_var == pytest.approx(0.1)

    def test_expected_shortfall(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert result.historical_expected_shortfall == pytest.approx(0.1)

    def test_parametric_tail_risk(self, prices, weights):
        result = analyze_portfolio_performance(
            prices,
            weights,
        )

        assert np.isfinite(result.parametric_var)

        assert result.parametric_expected_shortfall >= result.parametric_var

    def test_single_asset(self, prices):
        result = analyze_portfolio_performance(
            prices[["A"]],
            pd.Series([1.0], index=["A"]),
        )

        assert result.asset_count == 1

        assert result.total_return == pytest.approx(-0.04)

    def test_reordered_weights(self, prices, weights):
        first = analyze_portfolio_performance(
            prices,
            weights,
        )

        second = analyze_portfolio_performance(
            prices,
            weights.iloc[::-1],
        )

        pd.testing.assert_series_equal(
            first.wealth,
            second.wealth,
        )

    def test_inputs_not_modified(self, prices, weights):
        original_prices = prices.copy(deep=True)
        original_weights = weights.copy(deep=True)

        analyze_portfolio_performance(
            prices,
            weights,
        )

        pd.testing.assert_frame_equal(
            prices,
            original_prices,
        )

        pd.testing.assert_series_equal(
            weights,
            original_weights,
        )


class TestPortfolioPerformanceValidation:
    def test_invalid_input_type(self, weights):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                [100.0, 110.0, 90.0],
                weights,
            )

    def test_insufficient_observations(self, prices, weights):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices.iloc[:2],
                weights,
            )

    def test_invalid_prices(self, prices, weights):
        prices.iloc[0, 0] = 0.0

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
            )

    def test_missing_prices(self, prices, weights):
        prices.iloc[0, 0] = np.nan

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
            )

    def test_invalid_weights(self, prices):
        weights = pd.Series(
            [0.4, 0.4],
            index=["A", "B"],
        )

        with pytest.raises(PortfolioConstraintError):
            analyze_portfolio_performance(
                prices,
                weights,
            )

    def test_mismatched_labels(self, prices):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "C"],
        )

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
            )

    def test_invalid_strategy(self, prices, weights):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
                strategy="unknown",
            )

    @pytest.mark.parametrize(
        "capital",
        [0.0, -1.0, np.nan, np.inf, True],
    )
    def test_invalid_capital(self, prices, weights, capital):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
                initial_capital=capital,
            )

    @pytest.mark.parametrize(
        "frequency",
        [0, -1, True, 2.5],
    )
    def test_invalid_frequency(self, prices, weights, frequency):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
                periods_per_year=frequency,
            )

    @pytest.mark.parametrize(
        "confidence",
        [0.0, 1.0, np.nan, True],
    )
    def test_invalid_confidence(self, prices, weights, confidence):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
                confidence_level=confidence,
            )

    @pytest.mark.parametrize(
        "rate",
        [-1.0, -2.0, np.nan, True],
    )
    def test_invalid_risk_free_rate(self, prices, weights, rate):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio_performance(
                prices,
                weights,
                annual_risk_free_rate=rate,
            )
