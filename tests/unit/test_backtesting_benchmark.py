"""Tests for historical benchmark and relative performance calculations."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.allocation import build_allocation_plan
from quantscope.backtesting.benchmark import (
    BenchmarkResult,
    compare_with_benchmark,
)
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestDataError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import execute_historical_portfolio


@pytest.fixture
def config():
    return BacktestConfig(
        initial_capital=100_000.0,
        lookback=2,
        min_training_observations=2,
        execution_delay=1,
        rebalance_frequency="never",
        transaction_cost_bps=0.0,
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [90.0, 95.0, 98.0, 100.0, 110.0, 121.0],
            "B": [90.0, 95.0, 98.0, 100.0, 95.0, 95.0],
        },
        index=pd.bdate_range("2024-01-02", periods=6),
    )


@pytest.fixture
def benchmark(prices):
    return pd.Series(
        [90.0, 95.0, 98.0, 100.0, 104.0, 105.0],
        index=prices.index,
        name="SPY",
    )


def run_execution(prices, config):
    plan = build_allocation_plan(prices, config)

    return execute_historical_portfolio(
        prices,
        plan,
        config,
    )


@pytest.fixture
def execution(prices, config):
    return run_execution(prices, config)


class TestBenchmarkStructure:
    def test_result_type(self, execution, benchmark):
        result = compare_with_benchmark(
            execution,
            benchmark,
            "SPY",
        )

        assert isinstance(result, BenchmarkResult)

    def test_benchmark_name(self, execution, benchmark):
        result = compare_with_benchmark(
            execution,
            benchmark,
            " SPY ",
        )

        assert result.benchmark_name == "SPY"

    def test_default_name(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_name == "Benchmark"

    def test_initial_capital(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.initial_capital == 100_000.0

    def test_periods_per_year(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.periods_per_year == 252

    def test_result_is_frozen(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        with pytest.raises(FrozenInstanceError):
            result.benchmark_name = "OTHER"

    def test_observation_count(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.observation_count == 2

    def test_evaluation_dates(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.evaluation_start == execution.evaluation_start
        assert result.evaluation_end == execution.evaluation_end

    def test_wealth_index(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_wealth.index.equals(execution.wealth.index)

    def test_return_index(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_returns.index.equals(execution.net_returns.index)

        assert result.active_returns.index.equals(execution.net_returns.index)


class TestBenchmarkWealth:
    def test_initial_wealth(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_wealth.iloc[0] == 100_000.0

    def test_exact_wealth_path(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        np.testing.assert_allclose(
            result.benchmark_wealth,
            [100_000.0, 104_000.0, 105_000.0],
        )

    def test_final_wealth(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_final_wealth == pytest.approx(105_000.0)

    def test_benchmark_returns(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        np.testing.assert_allclose(
            result.benchmark_returns,
            [0.04, 105.0 / 104.0 - 1.0],
        )

    def test_compounded_benchmark_returns(
        self,
        execution,
        benchmark,
    ):
        result = compare_with_benchmark(execution, benchmark)

        reconstructed = result.initial_capital * (1.0 + result.benchmark_returns).prod()

        assert reconstructed == pytest.approx(result.benchmark_final_wealth)

    def test_benchmark_total_return(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_total_return == pytest.approx(0.05)

    def test_portfolio_total_return(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.portfolio_total_return == pytest.approx(0.08)

    def test_excess_total_return(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.excess_total_return == pytest.approx(0.03)

    def test_relative_total_return(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.relative_total_return == pytest.approx(108_000.0 / 105_000.0 - 1.0)

    def test_cumulative_portfolio_returns(
        self,
        execution,
        benchmark,
    ):
        result = compare_with_benchmark(execution, benchmark)

        np.testing.assert_allclose(
            result.portfolio_cumulative_returns,
            [0.0, 0.025, 0.08],
        )

    def test_cumulative_benchmark_returns(
        self,
        execution,
        benchmark,
    ):
        result = compare_with_benchmark(execution, benchmark)

        np.testing.assert_allclose(
            result.benchmark_cumulative_returns,
            [0.0, 0.04, 0.05],
        )

    def test_relative_wealth(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        np.testing.assert_allclose(
            result.relative_wealth,
            execution.wealth.to_numpy() / result.benchmark_wealth.to_numpy(),
        )


class TestRelativeStatistics:
    def test_active_returns(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        expected = execution.net_returns - result.benchmark_returns

        np.testing.assert_allclose(
            result.active_returns,
            expected,
        )

    def test_tracking_error(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        expected = result.active_returns.std(ddof=1) * np.sqrt(252)

        assert result.annualized_tracking_error == pytest.approx(expected)

    def test_information_ratio(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        expected = result.active_returns.mean() * 252 / result.annualized_tracking_error

        assert result.information_ratio == pytest.approx(expected)

    def test_correlation(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        expected = execution.net_returns.corr(result.benchmark_returns)

        assert result.correlation == pytest.approx(expected)

    def test_beta(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        covariance = execution.net_returns.cov(result.benchmark_returns)

        variance = result.benchmark_returns.var(ddof=1)

        assert result.beta == pytest.approx(covariance / variance)

    def test_outperformance_frequency(
        self,
        execution,
        benchmark,
    ):
        result = compare_with_benchmark(execution, benchmark)

        assert result.outperformance_frequency == 0.5
        assert result.underperformance_frequency == 0.5
        assert result.equal_performance_frequency == 0.0

    def test_frequency_partition(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        total = (
            result.outperformance_frequency
            + result.underperformance_frequency
            + result.equal_performance_frequency
        )

        assert total == pytest.approx(1.0)

    def test_annualization_frequency(
        self,
        prices,
        config,
        benchmark,
    ):
        current = replace(
            config,
            periods_per_year=365,
        )

        execution = run_execution(prices, current)

        result = compare_with_benchmark(
            execution,
            benchmark,
        )

        expected = result.active_returns.std(ddof=1) * np.sqrt(365)

        assert result.annualized_tracking_error == pytest.approx(expected)


class TestDegenerateBenchmarks:
    def test_identical_portfolio_and_benchmark(
        self,
        prices,
        config,
    ):
        execution = run_execution(prices[["A"]], config)

        result = compare_with_benchmark(
            execution,
            prices["A"],
        )

        assert result.excess_total_return == pytest.approx(0.0)
        assert result.relative_total_return == pytest.approx(0.0)
        assert result.equal_performance_frequency == 1.0

        np.testing.assert_allclose(
            result.active_returns,
            0.0,
            atol=1e-12,
        )

    def test_zero_tracking_error(self, execution):
        benchmark = execution.wealth.copy()

        result = compare_with_benchmark(
            execution,
            benchmark,
        )

        assert result.annualized_tracking_error == 0.0
        assert result.information_ratio is None

    def test_constant_benchmark(self, execution, benchmark):
        constant = benchmark * 0.0 + 100.0

        result = compare_with_benchmark(execution, constant)

        assert result.benchmark_total_return == 0.0
        assert result.beta is None
        assert result.correlation is None

    def test_constant_portfolio(
        self,
        prices,
        config,
        benchmark,
    ):
        constant = prices * 0.0 + 100.0

        execution = run_execution(constant, config)

        result = compare_with_benchmark(
            execution,
            benchmark,
        )

        assert result.portfolio_total_return == 0.0
        assert result.beta == pytest.approx(0.0)
        assert result.correlation is None

    def test_both_investments_constant(
        self,
        prices,
        config,
        benchmark,
    ):
        execution = run_execution(
            prices * 0.0 + 100.0,
            config,
        )

        result = compare_with_benchmark(
            execution,
            benchmark * 0.0 + 100.0,
        )

        assert result.annualized_tracking_error == 0.0
        assert result.information_ratio is None
        assert result.beta is None
        assert result.correlation is None
        assert result.equal_performance_frequency == 1.0

    def test_single_return_observation(
        self,
        prices,
        config,
        benchmark,
    ):
        execution = run_execution(
            prices.iloc[:5],
            config,
        )

        result = compare_with_benchmark(
            execution,
            benchmark,
        )

        assert result.observation_count == 1
        assert result.annualized_tracking_error is None
        assert result.information_ratio is None
        assert result.correlation is None
        assert result.beta is None


class TestTransactionCostTreatment:
    def test_initial_fee_included_in_total_performance(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        execution = run_execution(prices[["A"]], current)

        result = compare_with_benchmark(
            execution,
            prices["A"],
        )

        assert result.portfolio_total_return < (result.benchmark_total_return)

        assert result.portfolio_cumulative_returns.iloc[0] < 0.0

        assert result.benchmark_cumulative_returns.iloc[0] == 0.0

    def test_benchmark_initial_capital_unaffected_by_fees(
        self,
        prices,
        config,
        benchmark,
    ):
        execution = run_execution(
            prices,
            replace(config, transaction_cost_bps=10.0),
        )

        result = compare_with_benchmark(execution, benchmark)

        assert result.benchmark_wealth.iloc[0] == 100_000.0

        assert execution.initial_invested_wealth < 100_000.0

    def test_initial_fee_not_in_periodic_active_returns(
        self,
        prices,
        config,
    ):
        execution = run_execution(
            prices[["A"]],
            replace(config, transaction_cost_bps=10.0),
        )

        result = compare_with_benchmark(
            execution,
            prices["A"],
        )

        np.testing.assert_allclose(
            result.active_returns,
            0.0,
            atol=1e-12,
        )

        assert result.relative_total_return < 0.0

    def test_rebalancing_fees_affect_active_returns(
        self,
        prices,
        config,
        benchmark,
    ):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        execution = run_execution(prices, current)

        result = compare_with_benchmark(execution, benchmark)

        assert result.active_returns.iloc[0] == pytest.approx(
            execution.net_returns.iloc[0] - result.benchmark_returns.iloc[0]
        )


class TestBenchmarkAlignment:
    def test_full_historical_benchmark(
        self,
        execution,
        benchmark,
    ):
        result = compare_with_benchmark(execution, benchmark)

        assert len(result.benchmark_wealth) == len(execution.wealth)

    def test_evaluation_only_benchmark(
        self,
        execution,
        benchmark,
    ):
        full = compare_with_benchmark(execution, benchmark)

        aligned = compare_with_benchmark(
            execution,
            benchmark.loc[execution.wealth.index],
        )

        pd.testing.assert_series_equal(
            full.benchmark_wealth,
            aligned.benchmark_wealth,
        )

    def test_missing_evaluation_date(
        self,
        execution,
        benchmark,
    ):
        invalid = benchmark.drop(execution.wealth.index[1])

        with pytest.raises(BacktestDataError):
            compare_with_benchmark(execution, invalid)

    def test_extra_future_date(self, execution, benchmark):
        extra = pd.Series(
            [110.0],
            index=pd.DatetimeIndex([benchmark.index[-1] + pd.Timedelta(days=1)]),
        )

        extended = pd.concat([benchmark, extra])

        original = compare_with_benchmark(execution, benchmark)

        changed = compare_with_benchmark(execution, extended)

        pd.testing.assert_series_equal(
            original.benchmark_wealth,
            changed.benchmark_wealth,
        )

    def test_unsorted_benchmark(self, execution, benchmark):
        with pytest.raises(BacktestDataError):
            compare_with_benchmark(
                execution,
                benchmark.iloc[::-1],
            )

    def test_duplicate_benchmark_date(
        self,
        execution,
        benchmark,
    ):
        invalid = pd.concat([benchmark, benchmark.iloc[-1:]])

        with pytest.raises(BacktestDataError):
            compare_with_benchmark(execution, invalid)

    def test_benchmark_input_not_modified(
        self,
        execution,
        benchmark,
    ):
        original = benchmark.copy(deep=True)

        compare_with_benchmark(execution, benchmark)

        pd.testing.assert_series_equal(
            benchmark,
            original,
        )

    def test_execution_input_not_modified(
        self,
        execution,
        benchmark,
    ):
        original = execution.wealth.copy(deep=True)

        compare_with_benchmark(execution, benchmark)

        pd.testing.assert_series_equal(
            execution.wealth,
            original,
        )

    def test_price_scale_invariance(
        self,
        execution,
        benchmark,
    ):
        first = compare_with_benchmark(execution, benchmark)

        second = compare_with_benchmark(
            execution,
            benchmark * 100.0,
        )

        np.testing.assert_allclose(
            first.benchmark_wealth,
            second.benchmark_wealth,
        )


class TestBenchmarkRepresentation:
    def test_frame_columns(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.to_frame().columns.tolist() == [
            "benchmark_wealth",
            "portfolio_cumulative_return",
            "benchmark_cumulative_return",
            "relative_wealth",
        ]

    def test_frame_index(self, execution, benchmark):
        result = compare_with_benchmark(execution, benchmark)

        assert result.to_frame().index.equals(execution.wealth.index)

    def test_frame_observation_count(
        self,
        execution,
        benchmark,
    ):
        result = compare_with_benchmark(execution, benchmark)

        assert len(result.to_frame()) == 3


class TestInvalidBenchmarkRequests:
    @pytest.mark.parametrize(
        "name",
        [None, 1, True, "", "   ", "X" * 101],
    )
    def test_invalid_name(
        self,
        execution,
        benchmark,
        name,
    ):
        with pytest.raises(BacktestValidationError):
            compare_with_benchmark(
                execution,
                benchmark,
                name,
            )

    @pytest.mark.parametrize(
        "value",
        [None, [], {}, "SPY", np.array([100.0, 101.0])],
    )
    def test_invalid_benchmark_container(
        self,
        execution,
        value,
    ):
        with pytest.raises(BacktestDataError):
            compare_with_benchmark(execution, value)

    @pytest.mark.parametrize(
        "value",
        [0.0, -1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_benchmark_prices(
        self,
        execution,
        benchmark,
        value,
    ):
        invalid = benchmark.copy()
        invalid.iloc[-1] = value

        with pytest.raises(BacktestDataError):
            compare_with_benchmark(execution, invalid)

    def test_invalid_execution(self, benchmark):
        with pytest.raises(BacktestValidationError):
            compare_with_benchmark(None, benchmark)

    def test_invalid_wealth(self, execution, benchmark):
        wealth = execution.wealth.copy()
        wealth.iloc[-1] = 0.0

        invalid = replace(execution, wealth=wealth)

        with pytest.raises(BacktestValidationError):
            compare_with_benchmark(invalid, benchmark)

    def test_invalid_portfolio_returns(
        self,
        execution,
        benchmark,
    ):
        returns = execution.net_returns.copy()
        returns.iloc[-1] = np.inf

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            compare_with_benchmark(invalid, benchmark)

    def test_inconsistent_portfolio_returns(
        self,
        execution,
        benchmark,
    ):
        returns = execution.net_returns.copy()
        returns.iloc[-1] += 0.5

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            compare_with_benchmark(invalid, benchmark)

    def test_misaligned_portfolio_returns(
        self,
        execution,
        benchmark,
    ):
        returns = execution.net_returns.copy()
        returns.index = returns.index + pd.Timedelta(days=1)

        invalid = replace(
            execution,
            net_returns=returns,
        )

        with pytest.raises(BacktestValidationError):
            compare_with_benchmark(invalid, benchmark)

    def test_benchmark_wealth_overflow(
        self,
        execution,
        benchmark,
    ):
        invalid = benchmark.copy()

        invalid.loc[execution.evaluation_start] = 1e-300
        invalid.loc[execution.evaluation_end] = 1e300

        with pytest.raises(BacktestCalculationError):
            compare_with_benchmark(execution, invalid)
