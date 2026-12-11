"""Tests for historical portfolio allocation strategies."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
    BacktestStrategyError,
)
from quantscope.backtesting.strategies import (
    build_strategy_portfolio_config,
    calculate_strategy_weights,
    validate_strategy_prices,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import PortfolioError
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_portfolio,
)


@pytest.fixture
def config():
    return BacktestConfig(
        lookback=30,
        min_training_observations=10,
    )


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=[0.0007, 0.0005, 0.0003],
        scale=[0.015, 0.010, 0.008],
        size=(30, 3),
    )

    wealth = np.vstack(
        [
            np.ones((1, 3)),
            np.cumprod(1.0 + returns, axis=0),
        ]
    )

    return pd.DataFrame(
        wealth * 100.0,
        index=pd.bdate_range(
            "2024-01-02",
            periods=31,
        ),
        columns=["AAPL", "MSFT", "SPY"],
    )


@pytest.fixture
def custom_weights():
    return pd.Series(
        [0.50, 0.30, 0.20],
        index=["AAPL", "MSFT", "SPY"],
        name="weight",
        dtype=np.float64,
    )


class TestStrategyPriceValidation:
    def test_valid_training_prices(self, prices, config):
        actual = validate_strategy_prices(
            prices,
            config,
        )

        pd.testing.assert_frame_equal(
            actual,
            prices,
        )

    def test_training_prices_are_independent(
        self,
        prices,
        config,
    ):
        actual = validate_strategy_prices(
            prices,
            config,
        )

        actual.iloc[0, 0] = 999.0

        assert prices.iloc[0, 0] == 100.0

    def test_exact_minimum_training_size(self, prices, config):
        actual = validate_strategy_prices(
            prices.iloc[:11],
            config,
        )

        assert len(actual) == 11

    def test_insufficient_training_history(self, prices, config):
        with pytest.raises(BacktestDataError):
            validate_strategy_prices(
                prices.iloc[:10],
                config,
            )

    def test_invalid_configuration(self, prices):
        with pytest.raises(BacktestConfigurationError):
            validate_strategy_prices(prices, None)

    @pytest.mark.parametrize(
        "value",
        [None, [], {}, pd.Series([100.0])],
    )
    def test_invalid_price_container(self, value, config):
        with pytest.raises(BacktestDataError):
            validate_strategy_prices(value, config)

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_training_values(
        self,
        prices,
        config,
        value,
    ):
        invalid = prices.copy()
        invalid.iloc[0, 0] = value

        with pytest.raises(BacktestDataError):
            validate_strategy_prices(invalid, config)

    def test_unsorted_training_prices(self, prices, config):
        with pytest.raises(BacktestDataError):
            validate_strategy_prices(
                prices.iloc[::-1],
                config,
            )

    def test_rolling_window_exceeds_lookback(self, prices, config):
        current = replace(
            config,
            lookback=20,
        )

        with pytest.raises(BacktestDataError):
            validate_strategy_prices(prices, current)

    def test_expanding_window_exceeds_lookback(self, prices, config):
        current = replace(
            config,
            window_type="expanding",
            lookback=20,
        )

        actual = validate_strategy_prices(
            prices,
            current,
        )

        assert len(actual) == 31


class TestEqualWeightStrategy:
    def test_equal_weights(self, prices, config):
        result = calculate_strategy_weights(
            prices,
            config,
        )

        np.testing.assert_allclose(
            result.to_numpy(),
            np.full(3, 1.0 / 3.0),
        )

    def test_weights_sum_to_one(self, prices, config):
        result = calculate_strategy_weights(
            prices,
            config,
        )

        assert result.sum() == pytest.approx(1.0)

    def test_asset_order_preserved(self, prices, config):
        result = calculate_strategy_weights(
            prices[["SPY", "AAPL", "MSFT"]],
            config,
        )

        assert result.index.tolist() == [
            "SPY",
            "AAPL",
            "MSFT",
        ]

    def test_single_asset(self, prices, config):
        result = calculate_strategy_weights(
            prices[["AAPL"]],
            config,
        )

        assert result.iloc[0] == pytest.approx(1.0)

    def test_constant_asset_prices(self, prices, config):
        constant = prices * 0.0 + 100.0

        result = calculate_strategy_weights(
            constant,
            config,
        )

        np.testing.assert_allclose(
            result,
            np.full(3, 1.0 / 3.0),
        )

    def test_feasible_constraints(self, prices, config):
        current = replace(
            config,
            constraints=PortfolioConstraints(
                max_weight=0.40,
            ),
        )

        result = calculate_strategy_weights(
            prices,
            current,
        )

        assert (result <= 0.40).all()

    def test_infeasible_constraints(self, prices, config):
        current = replace(
            config,
            constraints=PortfolioConstraints(
                max_weight=0.30,
            ),
        )

        with pytest.raises(BacktestStrategyError):
            calculate_strategy_weights(prices, current)

    def test_fixed_strategy_bypasses_optimizer(
        self,
        prices,
        config,
    ):
        with patch("quantscope.backtesting.strategies.analyze_portfolio") as optimizer:
            calculate_strategy_weights(prices, config)

        optimizer.assert_not_called()


class TestCustomWeightStrategy:
    def test_custom_allocations(
        self,
        prices,
        config,
        custom_weights,
    ):
        current = replace(
            config,
            method="custom_weight",
        )

        actual = calculate_strategy_weights(
            prices,
            current,
            custom_weights=custom_weights,
        )

        np.testing.assert_allclose(
            actual,
            custom_weights,
        )

    def test_custom_weight_alignment(
        self,
        prices,
        config,
        custom_weights,
    ):
        current = replace(
            config,
            method="custom_weight",
        )

        actual = calculate_strategy_weights(
            prices,
            current,
            custom_weights=custom_weights.iloc[::-1],
        )

        assert actual.index.tolist() == prices.columns.tolist()

        np.testing.assert_allclose(
            actual,
            custom_weights,
        )

    def test_missing_custom_weights(self, prices, config):
        current = replace(
            config,
            method="custom_weight",
        )

        with pytest.raises(
            BacktestStrategyError,
            match="requires custom_weights",
        ):
            calculate_strategy_weights(prices, current)

    def test_unexpected_custom_weights(
        self,
        prices,
        config,
        custom_weights,
    ):
        with pytest.raises(BacktestStrategyError):
            calculate_strategy_weights(
                prices,
                config,
                custom_weights=custom_weights,
            )

    @pytest.mark.parametrize(
        "values",
        [
            [0.3, 0.3, 0.3],
            [0.5, 0.5, 0.5],
            [-0.1, 0.6, 0.5],
            [np.nan, 0.5, 0.5],
            [np.inf, 0.0, 0.0],
        ],
    )
    def test_invalid_custom_weights(
        self,
        prices,
        config,
        values,
    ):
        current = replace(
            config,
            method="custom_weight",
        )

        weights = pd.Series(
            values,
            index=prices.columns,
        )

        with pytest.raises(BacktestStrategyError):
            calculate_strategy_weights(
                prices,
                current,
                custom_weights=weights,
            )

    def test_custom_weights_violate_constraints(
        self,
        prices,
        config,
        custom_weights,
    ):
        current = replace(
            config,
            method="custom_weight",
            constraints=PortfolioConstraints(
                max_weight=0.40,
            ),
        )

        with pytest.raises(BacktestStrategyError):
            calculate_strategy_weights(
                prices,
                current,
                custom_weights=custom_weights,
            )

    def test_custom_weights_are_not_modified(
        self,
        prices,
        config,
        custom_weights,
    ):
        current = replace(
            config,
            method="custom_weight",
        )

        before = custom_weights.copy(deep=True)

        calculate_strategy_weights(
            prices,
            current,
            custom_weights=custom_weights,
        )

        pd.testing.assert_series_equal(
            custom_weights,
            before,
        )


class TestPortfolioConfigurationMapping:
    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimized_configuration(self, config, method):
        current = replace(
            config,
            method=method,
        )

        actual = build_strategy_portfolio_config(current)

        assert isinstance(actual, PortfolioConfig)
        assert actual.method == method
        assert actual.strategy == "constant_weight"
        assert not actual.include_frontier

    def test_target_return_mapping(self, config):
        current = replace(
            config,
            method="target_return",
            target_return=0.12,
        )

        actual = build_strategy_portfolio_config(current)

        assert actual.target_return == 0.12

    def test_financial_parameter_mapping(self, config):
        current = replace(
            config,
            method="maximum_sharpe",
            initial_capital=25_000.0,
            periods_per_year=365,
            annual_risk_free_rate=0.02,
            confidence_level=0.99,
            expected_return_method="exponential",
            exponential_span=20,
            constraints=PortfolioConstraints(max_weight=0.60),
            price_field="close",
        )

        actual = build_strategy_portfolio_config(current)

        assert actual.initial_capital == 25_000.0
        assert actual.periods_per_year == 365
        assert actual.annual_risk_free_rate == 0.02
        assert actual.confidence_level == 0.99
        assert actual.expected_return_method == "exponential"
        assert actual.exponential_span == 20
        assert actual.constraints == current.constraints
        assert actual.price_field == "close"

    @pytest.mark.parametrize(
        "method",
        ["equal_weight", "custom_weight"],
    )
    def test_fixed_method_configuration_rejected(
        self,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
        )

        with pytest.raises(BacktestStrategyError):
            build_strategy_portfolio_config(current)


class TestOptimizedStrategies:
    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimizer_equivalence(
        self,
        prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
            constraints=PortfolioConstraints(
                max_weight=0.70,
            ),
        )

        actual = calculate_strategy_weights(
            prices,
            current,
        )

        expected = analyze_portfolio(
            prices,
            config=build_strategy_portfolio_config(current),
        ).weights

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-8,
            atol=1e-10,
        )

        assert actual.sum() == pytest.approx(1.0)
        assert (actual >= 0.0).all()
        assert (actual <= 0.70 + 1e-10).all()

    def test_target_return_strategy(self, prices, config):
        target = float(prices.pct_change().iloc[1:].mean().mean() * config.periods_per_year)

        current = replace(
            config,
            method="target_return",
            target_return=target,
        )

        weights = calculate_strategy_weights(
            prices,
            current,
        )

        expected_returns = prices.pct_change().iloc[1:].mean() * current.periods_per_year

        assert weights.sum() == pytest.approx(1.0)

        assert float(weights @ expected_returns) == pytest.approx(target, abs=1e-6)

    def test_optimizer_receives_only_training_prices(
        self,
        prices,
        config,
        custom_weights,
    ):
        current = replace(
            config,
            method="minimum_variance",
        )

        training = prices.iloc[:15]

        with patch(
            "quantscope.backtesting.strategies.analyze_portfolio",
            return_value=SimpleNamespace(
                weights=custom_weights,
            ),
        ) as optimizer:
            calculate_strategy_weights(
                training,
                current,
            )

        optimizer.assert_called_once()

        received = optimizer.call_args.args[0]

        pd.testing.assert_frame_equal(
            received,
            training,
        )

        assert received.index.max() == training.index.max()

    def test_optimizer_error_wrapping(self, prices, config):
        current = replace(
            config,
            method="minimum_variance",
        )

        with (
            patch(
                "quantscope.backtesting.strategies.analyze_portfolio",
                side_effect=PortfolioError("Synthetic failure"),
            ),
            pytest.raises(
                BacktestStrategyError,
                match="Historical portfolio allocation failed",
            ),
        ):
            calculate_strategy_weights(
                prices,
                current,
            )

    def test_repeatable_optimization(self, prices, config):
        current = replace(
            config,
            method="minimum_variance",
        )

        first = calculate_strategy_weights(
            prices,
            current,
        )

        second = calculate_strategy_weights(
            prices,
            current,
        )

        pd.testing.assert_series_equal(first, second)

    def test_training_input_not_modified(self, prices, config):
        current = replace(
            config,
            method="minimum_variance",
        )

        original = prices.copy(deep=True)

        calculate_strategy_weights(
            prices,
            current,
        )

        pd.testing.assert_frame_equal(
            prices,
            original,
        )
