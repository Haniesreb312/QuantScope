"""Numerical stability tests for historical backtesting."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.benchmark import _relative_statistics
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.service import run_backtest


@pytest.fixture
def config():
    return BacktestConfig(
        initial_capital=100_000.0,
        lookback=30,
        min_training_observations=10,
        rebalance_frequency="never",
        transaction_cost_bps=0.0,
    )


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=0.0005,
        scale=0.015,
        size=119,
    )

    values = np.concatenate(
        [
            [100.0],
            100.0 * np.cumprod(1.0 + returns),
        ]
    )

    return pd.DataFrame(
        {"SPY": values},
        index=pd.bdate_range(
            "2024-01-02",
            periods=120,
        ),
    )


class TestTrackingErrorStability:
    def test_exact_self_comparison(self):
        returns = np.array(
            [0.01, -0.02, 0.03, -0.01],
            dtype=np.float64,
        )

        tracking, information, correlation, beta = _relative_statistics(
            returns,
            returns,
            252,
        )

        assert tracking == 0.0
        assert information is None
        assert correlation == pytest.approx(1.0)
        assert beta == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "noise",
        [1e-16, 1e-15, 1e-14],
    )
    def test_near_identical_returns(self, noise):
        benchmark = np.array(
            [0.01, -0.02, 0.03, -0.01],
            dtype=np.float64,
        )

        portfolio = benchmark + np.array([noise, -noise, noise, -noise])

        tracking, information, correlation, beta = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        assert tracking <= 1e-12
        assert information is None
        assert correlation == pytest.approx(1.0)
        assert beta == pytest.approx(1.0)

    def test_constant_active_return(self):
        benchmark = np.array([0.01, -0.02, 0.03, -0.01])

        portfolio = benchmark + 0.001

        tracking, information, _, _ = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        assert tracking <= 1e-12
        assert information is None

    def test_meaningful_tracking_error_preserved(self):
        benchmark = np.array([0.01, -0.02, 0.03, -0.01])

        portfolio = np.array([0.02, -0.01, 0.025, -0.015])

        tracking, information, _, _ = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        active = portfolio - benchmark

        expected_tracking = np.std(active, ddof=1) * np.sqrt(252)

        expected_information = np.mean(active) * 252 / expected_tracking

        assert tracking == pytest.approx(expected_tracking)

        assert information == pytest.approx(expected_information)


class TestVarianceStability:
    @pytest.mark.parametrize(
        "noise",
        [0.0, 1e-16, 1e-15, 1e-14],
    )
    def test_near_constant_benchmark(self, noise):
        benchmark = np.array([noise, -noise, noise, -noise])

        portfolio = np.array([0.01, -0.02, 0.03, -0.01])

        _, _, correlation, beta = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        assert correlation is None
        assert beta is None

    def test_near_constant_portfolio(self):
        benchmark = np.array([0.01, -0.02, 0.03, -0.01])

        portfolio = np.array([1e-15, -1e-15, 1e-15, -1e-15])

        _, _, correlation, beta = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        assert correlation is None
        assert beta == pytest.approx(
            0.0,
            abs=1e-12,
        )

    def test_meaningful_beta_preserved(self):
        benchmark = np.array([0.01, -0.02, 0.03, -0.01])

        portfolio = benchmark * 1.5

        _, _, correlation, beta = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        assert correlation == pytest.approx(1.0)
        assert beta == pytest.approx(1.5)

    def test_negative_beta_preserved(self):
        benchmark = np.array([0.01, -0.02, 0.03, -0.01])

        portfolio = -benchmark

        _, _, correlation, beta = _relative_statistics(
            portfolio,
            benchmark,
            252,
        )

        assert correlation == pytest.approx(-1.0)
        assert beta == pytest.approx(-1.0)


class TestNumericalServiceIntegration:
    def test_single_asset_benchmark_comparison(
        self,
        prices,
        config,
    ):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
            benchmark_name="SPY",
        )

        benchmark = result.benchmark

        assert benchmark is not None

        assert benchmark.relative_total_return == pytest.approx(
            0.0,
            abs=1e-12,
        )

        assert benchmark.annualized_tracking_error <= 1e-12
        assert benchmark.information_ratio is None
        assert benchmark.correlation == pytest.approx(1.0)
        assert benchmark.beta == pytest.approx(1.0)

    def test_initial_fee_not_hidden(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = run_backtest(
            prices,
            current,
            benchmark_prices=prices["SPY"],
            benchmark_name="SPY",
        )

        benchmark = result.benchmark

        assert benchmark is not None
        assert benchmark.relative_total_return < 0.0
        assert benchmark.information_ratio is None

    def test_constant_prices(
        self,
        prices,
        config,
    ):
        constant = prices * 0.0 + 100.0

        result = run_backtest(
            constant,
            config,
            benchmark_prices=constant["SPY"],
        )

        assert result.total_return == pytest.approx(0.0)
        assert result.performance.sharpe_ratio is None
        assert result.performance.sortino_ratio is None
        assert result.benchmark.information_ratio is None
        assert result.benchmark.beta is None
        assert result.benchmark.correlation is None

    def test_undefined_ratios_in_summary(
        self,
        prices,
        config,
    ):
        result = run_backtest(
            prices,
            config,
            benchmark_prices=prices["SPY"],
        )

        summary = result.summary()

        assert summary["information_ratio"] is None
        assert summary["beta"] == pytest.approx(1.0)
        assert summary["correlation"] == pytest.approx(1.0)
