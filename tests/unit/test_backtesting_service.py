"""Tests for the unified historical backtesting service."""

import json
from dataclasses import FrozenInstanceError, replace
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
    BacktestStrategyError,
    BacktestValidationError,
)
from quantscope.backtesting.service import (
    BacktestResult,
    run_backtest,
    run_market_backtest,
)

START = date(2024, 1, 1)
END = date(2025, 1, 1)

PATCH_TARGET = "quantscope.backtesting.service.get_price_matrix"


@pytest.fixture
def config():
    return BacktestConfig(
        lookback=30,
        min_training_observations=10,
        rebalance_frequency="monthly",
        transaction_cost_bps=10.0,
    )


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=[0.0007, 0.0005, 0.0003],
        scale=[0.015, 0.010, 0.008],
        size=(119, 3),
    )

    values = np.vstack(
        [
            np.ones((1, 3)),
            np.cumprod(1.0 + returns, axis=0),
        ]
    )

    return pd.DataFrame(
        values * 100.0,
        index=pd.bdate_range("2024-01-02", periods=120),
        columns=["AAPL", "MSFT", "SPY"],
    )


@pytest.fixture
def result(prices, config):
    return run_backtest(prices, config)


class TestServiceStructure:
    def test_result_type(self, result):
        assert isinstance(result, BacktestResult)

    def test_immutable_result(self, result):
        with pytest.raises(FrozenInstanceError):
            result.config = None

    def test_asset_count(self, result):
        assert result.asset_count == 3

    def test_asset_order(self, result):
        assert result.assets == ("AAPL", "MSFT", "SPY")

    def test_historical_dates(self, result, prices):
        assert result.historical_start == prices.index[0]
        assert result.historical_end == prices.index[-1]

    def test_historical_observations(self, result):
        assert result.historical_observation_count == 120

    def test_evaluation_start(self, result, prices):
        assert result.evaluation_start == prices.index[11]

    def test_evaluation_end(self, result, prices):
        assert result.evaluation_end == prices.index[-1]

    def test_evaluation_count(self, result):
        assert result.evaluation_return_count == 108

    def test_final_wealth(self, result):
        assert result.final_wealth == result.execution.final_wealth

    def test_total_return(self, result):
        assert result.total_return == result.performance.total_return

    def test_no_benchmark_by_default(self, result):
        assert result.benchmark is None
        assert not result.has_benchmark

    def test_default_configuration(self, prices):
        result = run_backtest(prices)

        assert result.config == BacktestConfig()


class TestFinancialReconciliation:
    def test_walk_forward_total_return(self, result):
        assert result.walk_forward.compounded_net_return == pytest.approx(result.total_return)

    def test_performance_final_wealth(self, result):
        assert result.performance.final_wealth == result.final_wealth

    def test_transaction_cost_agreement(self, result):
        assert result.walk_forward.total_transaction_cost == pytest.approx(
            result.performance.total_transaction_cost
        )

    def test_allocation_count(self, result):
        assert result.plan.decision_count == result.execution.allocation_count
        assert result.plan.decision_count == result.walk_forward.fold_count

    def test_fallback_count(self, result):
        assert result.fallback_count == 0

    @pytest.mark.parametrize(
        "frequency",
        ["daily", "weekly", "monthly", "quarterly", "yearly", "never"],
    )
    def test_supported_frequencies(self, prices, config, frequency):
        current = replace(config, rebalance_frequency=frequency)
        result = run_backtest(prices, current)

        assert result.config.rebalance_frequency == frequency
        assert result.evaluation_return_count == 108

    @pytest.mark.parametrize("window_type", ["rolling", "expanding"])
    def test_optimized_windows(self, prices, config, window_type):
        current = replace(
            config,
            method="minimum_variance",
            window_type=window_type,
        )

        result = run_backtest(prices, current)

        assert result.config.window_type == window_type

        np.testing.assert_allclose(
            result.plan.target_weights.sum(axis=1),
            1.0,
            atol=1e-10,
        )

    def test_custom_weight_strategy(self, prices, config):
        current = replace(config, method="custom_weight")

        weights = pd.Series(
            [0.50, 0.30, 0.20],
            index=prices.columns,
        )

        result = run_backtest(
            prices,
            current,
            custom_weights=weights,
        )

        np.testing.assert_allclose(
            result.plan.initial_decision.weights,
            weights,
        )

    def test_repeatability(self, prices, config):
        first = run_backtest(prices, config)
        second = run_backtest(prices, config)

        pd.testing.assert_series_equal(
            first.execution.wealth,
            second.execution.wealth,
        )

    def test_input_immutability(self, prices, config):
        original = prices.copy(deep=True)

        run_backtest(prices, config)

        pd.testing.assert_frame_equal(prices, original)

    def test_future_price_isolation(self, prices, config):
        current = replace(config, method="minimum_variance")

        original = run_backtest(prices, current)

        modified_prices = prices.copy()
        modified_prices.iloc[-1, :] *= 2.0

        modified = run_backtest(modified_prices, current)

        pd.testing.assert_series_equal(
            original.execution.wealth.iloc[:-1],
            modified.execution.wealth.iloc[:-1],
        )


class TestBenchmarkService:
    def test_benchmark_available(self, prices, config):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
            benchmark_name="SPY",
        )

        assert result.has_benchmark
        assert result.benchmark.benchmark_name == "SPY"

    def test_default_benchmark_name(self, prices, config):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
        )

        assert result.benchmark.benchmark_name == "Benchmark"

    def test_aligned_benchmark(self, prices, config):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
        )

        assert result.benchmark.benchmark_wealth.index.equals(result.execution.wealth.index)

    def test_benchmark_return_agreement(self, prices, config):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
        )

        assert result.benchmark.portfolio_total_return == pytest.approx(result.total_return)

    def test_benchmark_does_not_change_allocations(self, prices, config):
        plain = run_backtest(prices, config)

        compared = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
        )

        pd.testing.assert_series_equal(
            plain.execution.wealth,
            compared.execution.wealth,
        )


class TestResultRepresentation:
    def test_summary_fields(self, result):
        summary = result.summary()

        assert summary["asset_count"] == 3
        assert summary["method"] == "equal_weight"
        assert summary["final_wealth"] == result.final_wealth

    def test_summary_json_serializable(self, result):
        serialized = json.dumps(
            result.summary(),
            allow_nan=False,
        )

        assert json.loads(serialized)["asset_count"] == 3

    def test_optional_benchmark_summary(self, result):
        assert "benchmark_name" not in result.summary()

    def test_benchmark_summary(self, prices, config):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
            benchmark_name="SPY",
        )

        summary = result.summary()

        assert summary["benchmark_name"] == "SPY"
        assert "information_ratio" in summary

        json.dumps(summary, allow_nan=False)

    def test_performance_frame(self, result):
        frame = result.performance_frame()

        assert frame.index.equals(result.execution.wealth.index)

        assert frame.columns.tolist() == [
            "wealth",
            "cumulative_return",
            "drawdown",
            "transaction_cost",
            "gross_turnover",
        ]

    def test_benchmark_performance_frame(self, prices, config):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
        )

        frame = result.performance_frame()

        assert "benchmark_wealth" in frame.columns
        assert "relative_wealth" in frame.columns
        assert not frame.isna().any().any()


class TestMarketService:
    def test_market_data_retrieved_once(self, prices, config):
        with patch(PATCH_TARGET, return_value=prices) as retrieve:
            result = run_market_backtest(
                ["AAPL", "MSFT", "SPY"],
                START,
                END,
                config,
            )

        retrieve.assert_called_once_with(
            ["AAPL", "MSFT", "SPY"],
            START,
            END,
            price_field=config.price_field,
        )

        assert result.asset_count == 3

    def test_existing_benchmark_reuses_data(self, prices, config):
        with patch(PATCH_TARGET, return_value=prices) as retrieve:
            result = run_market_backtest(
                ["AAPL", "MSFT", "SPY"],
                START,
                END,
                config,
                benchmark_symbol="SPY",
            )

        assert retrieve.call_count == 1
        assert result.has_benchmark

    def test_external_benchmark_retrieved_separately(self, prices, config):
        portfolio = prices[["AAPL", "MSFT"]]

        with patch(
            PATCH_TARGET,
            side_effect=[portfolio, prices[["SPY"]]],
        ) as retrieve:
            result = run_market_backtest(
                ["AAPL", "MSFT"],
                START,
                END,
                config,
                benchmark_symbol="SPY",
            )

        assert retrieve.call_count == 2
        assert result.assets == ("AAPL", "MSFT")
        assert result.benchmark.benchmark_name == "SPY"

    def test_database_and_direct_equivalence(self, prices, config):
        direct = run_backtest(prices, config)

        with patch(PATCH_TARGET, return_value=prices):
            market = run_market_backtest(
                list(prices.columns),
                START,
                END,
                config,
            )

        pd.testing.assert_series_equal(
            direct.execution.wealth,
            market.execution.wealth,
        )

    def test_retrieval_error_wrapping(self, config):
        with (
            patch(
                PATCH_TARGET,
                side_effect=AnalyticsError("Synthetic data failure"),
            ),
            pytest.raises(
                BacktestDataError,
                match="Historical market data retrieval failed",
            ),
        ):
            run_market_backtest(
                ["AAPL"],
                START,
                END,
                config,
            )


class TestInvalidRequests:
    def test_invalid_configuration(self, prices):
        with pytest.raises(BacktestConfigurationError):
            run_backtest(prices, "invalid")

    def test_invalid_prices(self, config):
        with pytest.raises(BacktestDataError):
            run_backtest(None, config)

    def test_insufficient_history(self, prices, config):
        with pytest.raises(BacktestDataError):
            run_backtest(prices.iloc[:3], config)

    def test_benchmark_name_without_data(self, prices, config):
        with pytest.raises(BacktestValidationError):
            run_backtest(prices, config, benchmark_name="SPY")

    def test_missing_custom_weights(self, prices, config):
        current = replace(config, method="custom_weight")

        with pytest.raises(BacktestStrategyError):
            run_backtest(prices, current)

    def test_invalid_fallback(self, prices, config):
        with pytest.raises(BacktestConfigurationError):
            run_backtest(
                prices,
                config,
                fallback_policy="unknown",
            )

    def test_missing_benchmark_observation(self, prices, config):
        benchmark = prices["SPY"].drop(prices.index[-1])

        with pytest.raises(BacktestDataError):
            run_backtest(
                prices,
                config,
                benchmark_prices=benchmark,
            )
