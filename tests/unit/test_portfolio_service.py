"""Tests for the unified portfolio intelligence service."""

from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import MarketDataNotFoundError
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.service import (
    PortfolioAnalysisResult,
    PortfolioConfig,
    analyze_market_portfolio,
    analyze_portfolio,
)


@pytest.fixture
def prices():
    returns = np.array(
        [
            [0.02, 0.01, -0.01],
            [-0.01, 0.03, 0.02],
            [0.03, -0.01, 0.01],
            [0.01, 0.02, 0.03],
            [-0.02, -0.01, 0.01],
            [0.04, 0.01, -0.02],
            [0.01, 0.03, 0.02],
            [0.02, -0.02, 0.04],
        ]
    )

    values = (
        np.vstack(
            [
                np.ones(3),
                np.cumprod(1.0 + returns, axis=0),
            ]
        )
        * 100.0
    )

    return pd.DataFrame(
        values,
        columns=["A", "B", "C"],
        index=pd.date_range(
            "2024-01-02",
            periods=len(values),
        ),
    )


@pytest.fixture
def config():
    return PortfolioConfig(
        periods_per_year=12,
        frontier_points=5,
    )


@pytest.fixture
def result(prices, config):
    return analyze_portfolio(
        prices,
        config,
    )


class TestPortfolioConfig:
    def test_default_configuration(self):
        config = PortfolioConfig()

        assert config.method == "equal_weight"
        assert config.strategy == "constant_weight"
        assert config.periods_per_year == 252
        assert config.initial_capital == 10000.0
        assert config.include_frontier is True
        assert config.frontier_points == 50

    @pytest.mark.parametrize(
        "parameters",
        [
            {"method": "invalid"},
            {"strategy": "invalid"},
            {"initial_capital": 0.0},
            {"initial_capital": -1.0},
            {"initial_capital": np.nan},
            {"initial_capital": True},
            {"annual_risk_free_rate": -1.0},
            {"annual_risk_free_rate": np.inf},
            {"periods_per_year": 0},
            {"periods_per_year": True},
            {"confidence_level": 0.0},
            {"confidence_level": 1.0},
            {"confidence_level": np.nan},
            {"expected_return_method": "invalid"},
            {"exponential_span": 1},
            {"exponential_span": True},
            {"exponential_span": 2.5},
            {"constraints": "invalid"},
            {"method": "target_return"},
            {"method": "target_return", "target_return": np.nan},
            {"target_return": 0.10},
            {"include_frontier": 1},
            {"include_frontier": None},
            {"frontier_points": 1},
            {"frontier_points": 501},
            {"frontier_points": True},
            {"frontier_points": 2.5},
            {"price_field": "invalid"},
        ],
    )
    def test_invalid_configuration(self, parameters):
        with pytest.raises(PortfolioValidationError):
            PortfolioConfig(**parameters)

    def test_target_configuration(self):
        config = PortfolioConfig(
            method="target_return",
            target_return=0.15,
        )

        assert config.target_return == 0.15


class TestPortfolioService:
    def test_result_type(self, result):
        assert isinstance(
            result,
            PortfolioAnalysisResult,
        )

    def test_asset_count(self, result):
        assert result.asset_count == 3

    def test_price_observations(self, result):
        assert result.price_observations == 9

    def test_return_observations(self, result):
        assert result.return_observations == 8

    def test_equal_weight_allocation(self, result):
        np.testing.assert_allclose(
            result.weights,
            np.full(3, 1.0 / 3.0),
        )

    def test_capital_preservation(self, result):
        assert result.capital_allocations.sum() == pytest.approx(result.config.initial_capital)

    def test_expected_returns_shape(self, result):
        assert result.expected_returns.shape == (3,)

    def test_covariance_shape(self, result):
        assert result.annualized_covariance.shape == (3, 3)

    def test_asset_summary_shape(self, result):
        assert result.asset_summary.shape == (3, 8)

    def test_expected_return_consistency(self, result):
        expected = float(result.weights @ result.expected_returns)

        assert result.expected_portfolio_return == pytest.approx(expected)

    def test_expected_volatility_consistency(self, result):
        weights = result.weights.to_numpy()

        variance = weights @ result.annualized_covariance.to_numpy() @ weights

        assert result.expected_portfolio_volatility == pytest.approx(np.sqrt(variance))

    def test_expected_sharpe_consistency(self, result):
        expected = (
            result.expected_portfolio_return - result.config.annual_risk_free_rate
        ) / result.expected_portfolio_volatility

        assert result.expected_sharpe_ratio == pytest.approx(expected)

    def test_realized_volatility_consistency(self, result):
        assert result.performance.annualized_volatility == pytest.approx(
            result.expected_portfolio_volatility
        )

    def test_risk_contribution_consistency(self, result):
        total = result.risk_contributions.contributions["percentage_risk_contribution"].sum()

        assert total == pytest.approx(1.0)

    def test_expected_return_contributions(self, result):
        total = result.asset_summary["expected_return_contribution"].sum()

        assert total == pytest.approx(result.expected_portfolio_return)

    def test_frontier_generated(self, result):
        assert result.frontier is not None
        assert result.frontier.point_count == 5

    def test_no_optimization_for_equal_weight(self, result):
        assert result.optimization is None

    def test_frontier_disabled(self, prices):
        result = analyze_portfolio(
            prices,
            PortfolioConfig(include_frontier=False),
        )

        assert result.frontier is None

    def test_default_config(self, prices):
        result = analyze_portfolio(prices)

        assert result.config.method == "equal_weight"
        assert result.frontier.point_count == 50

    def test_custom_allocations(self, prices):
        result = analyze_portfolio(
            prices,
            PortfolioConfig(
                method="custom_weight",
                include_frontier=False,
            ),
            custom_weights={
                "A": 0.5,
                "B": 0.3,
                "C": 0.2,
            },
        )

        np.testing.assert_allclose(
            result.weights,
            [0.5, 0.3, 0.2],
        )

        assert result.optimization is None

    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimized_portfolios(self, prices, method):
        result = analyze_portfolio(
            prices,
            PortfolioConfig(
                method=method,
                include_frontier=False,
            ),
        )

        assert result.optimization is not None
        assert result.optimization.method == method

        np.testing.assert_allclose(
            result.weights,
            result.optimization.weights,
        )

        assert result.expected_portfolio_return == pytest.approx(
            result.optimization.expected_return
        )

        assert result.expected_portfolio_volatility == pytest.approx(result.optimization.volatility)

    def test_target_return_portfolio(self, prices):
        baseline = analyze_portfolio(
            prices,
            PortfolioConfig(
                periods_per_year=12,
                include_frontier=False,
            ),
        )

        target = (baseline.minimum_feasible_return + baseline.maximum_feasible_return) / 2.0

        result = analyze_portfolio(
            prices,
            PortfolioConfig(
                method="target_return",
                periods_per_year=12,
                target_return=target,
                include_frontier=False,
            ),
        )

        assert result.expected_portfolio_return == pytest.approx(
            target,
            abs=1e-8,
        )

    def test_constrained_portfolio(self, prices):
        result = analyze_portfolio(
            prices,
            PortfolioConfig(
                method="maximum_sharpe",
                constraints=PortfolioConstraints(
                    min_weight=0.20,
                    max_weight=0.50,
                ),
                include_frontier=False,
            ),
        )

        assert (result.weights >= 0.20 - 1e-10).all()
        assert (result.weights <= 0.50 + 1e-10).all()

    def test_buy_and_hold_strategy(self, prices):
        result = analyze_portfolio(
            prices,
            PortfolioConfig(
                strategy="buy_and_hold",
                include_frontier=False,
            ),
        )

        assert result.performance.strategy == "buy_and_hold"

        expected = (prices.iloc[-1] / prices.iloc[0] * result.capital_allocations).sum()

        assert result.performance.final_wealth == pytest.approx(expected)

    def test_exponential_estimates(self, prices):
        historical = analyze_portfolio(
            prices,
            PortfolioConfig(include_frontier=False),
        )

        exponential = analyze_portfolio(
            prices,
            PortfolioConfig(
                expected_return_method="exponential",
                exponential_span=3,
                include_frontier=False,
            ),
        )

        assert not np.allclose(
            historical.expected_returns,
            exponential.expected_returns,
        )

    def test_custom_financial_parameters(self, prices):
        result = analyze_portfolio(
            prices,
            PortfolioConfig(
                initial_capital=25000.0,
                annual_risk_free_rate=0.03,
                periods_per_year=12,
                confidence_level=0.99,
                include_frontier=False,
            ),
        )

        assert result.performance.initial_capital == 25000.0
        assert result.performance.confidence_level == 0.99
        assert result.performance.periods_per_year == 12

        assert result.performance.annual_risk_free_rate == 0.03

    def test_constant_price_portfolio(self):
        prices = pd.DataFrame({"A": [100.0, 100.0, 100.0]})

        result = analyze_portfolio(
            prices,
            PortfolioConfig(include_frontier=False),
        )

        assert result.expected_portfolio_return == 0.0
        assert result.expected_portfolio_volatility == 0.0
        assert result.expected_sharpe_ratio is None
        assert result.performance.sharpe_ratio is None

    def test_inputs_not_modified(self, prices):
        original = prices.copy(deep=True)

        analyze_portfolio(
            prices,
            PortfolioConfig(include_frontier=False),
        )

        pd.testing.assert_frame_equal(
            prices,
            original,
        )


class TestPortfolioServiceValidation:
    def test_invalid_config(self, prices):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(
                prices,
                config="invalid",
            )

    def test_invalid_prices_type(self):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio([100.0, 110.0, 120.0])

    def test_insufficient_observations(self, prices):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(prices.iloc[:2])

    def test_invalid_prices(self, prices):
        prices.iloc[0, 0] = 0.0

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(prices)

    def test_missing_prices(self, prices):
        prices.iloc[0, 0] = np.nan

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(prices)

    def test_missing_custom_weights(self, prices):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(
                prices,
                PortfolioConfig(method="custom_weight"),
            )

    def test_unexpected_custom_weights(self, prices):
        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(
                prices,
                custom_weights={"A": 1.0},
            )

    def test_infeasible_constraints(self, prices):
        with pytest.raises(PortfolioConstraintError):
            analyze_portfolio(
                prices,
                PortfolioConfig(constraints=PortfolioConstraints(max_weight=0.20)),
            )

    def test_infeasible_target(self, prices):
        with pytest.raises(PortfolioConstraintError):
            analyze_portfolio(
                prices,
                PortfolioConfig(
                    method="target_return",
                    target_return=100.0,
                    include_frontier=False,
                ),
            )

    def test_multiindex_prices(self, prices):
        prices.index = pd.MultiIndex.from_arrays(
            [
                np.arange(len(prices)),
                np.zeros(len(prices)),
            ]
        )

        with pytest.raises(PortfolioValidationError):
            analyze_portfolio(prices)


class TestMarketPortfolioService:
    def test_market_retrieval(self, prices):
        config = PortfolioConfig(include_frontier=False)

        with patch(
            "quantscope.portfolio.service.get_price_matrix",
            return_value=prices,
        ) as mocked:
            result = analyze_market_portfolio(
                ["A", "B", "C"],
                date(2024, 1, 1),
                date(2025, 1, 1),
                config=config,
            )

        mocked.assert_called_once_with(
            symbols=["A", "B", "C"],
            start=date(2024, 1, 1),
            end=date(2025, 1, 1),
            price_field="adjusted_close",
        )

        assert result.asset_count == 3

    def test_custom_price_field(self, prices):
        with patch(
            "quantscope.portfolio.service.get_price_matrix",
            return_value=prices,
        ) as mocked:
            analyze_market_portfolio(
                ["A", "B", "C"],
                date(2024, 1, 1),
                date(2025, 1, 1),
                config=PortfolioConfig(
                    price_field="close",
                    include_frontier=False,
                ),
            )

        assert mocked.call_args.kwargs["price_field"] == "close"

    def test_missing_market_data(self):
        with (
            patch(
                "quantscope.portfolio.service.get_price_matrix",
                side_effect=MarketDataNotFoundError("No historical observations."),
            ),
            pytest.raises(PortfolioValidationError),
        ):
            analyze_market_portfolio(
                ["A"],
                date(2024, 1, 1),
                date(2025, 1, 1),
            )

    def test_invalid_market_config(self):
        with pytest.raises(PortfolioValidationError):
            analyze_market_portfolio(
                ["A"],
                date(2024, 1, 1),
                date(2025, 1, 1),
                config="invalid",
            )

    def test_market_custom_weights(self, prices):
        with patch(
            "quantscope.portfolio.service.get_price_matrix",
            return_value=prices,
        ):
            result = analyze_market_portfolio(
                ["A", "B", "C"],
                date(2024, 1, 1),
                date(2025, 1, 1),
                config=PortfolioConfig(
                    method="custom_weight",
                    include_frontier=False,
                ),
                custom_weights={
                    "A": 0.4,
                    "B": 0.3,
                    "C": 0.3,
                },
            )

        np.testing.assert_allclose(
            result.weights,
            [0.4, 0.3, 0.3],
        )
