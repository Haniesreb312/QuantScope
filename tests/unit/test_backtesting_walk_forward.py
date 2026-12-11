"""Tests for chronological walk-forward strategy evaluation."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest
from quantscope.backtesting.walk_forward import (
    WalkForwardFold,
    WalkForwardResult,
    _calculate_fold_return,
    analyze_walk_forward,
)

from quantscope.backtesting.allocation import build_allocation_plan
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import execute_historical_portfolio


@pytest.fixture
def config():
    return BacktestConfig(
        initial_capital=100_000.0,
        lookback=10,
        min_training_observations=5,
        execution_delay=1,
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


def run_execution(prices, config, fallback_policy="raise"):
    plan = build_allocation_plan(
        prices,
        config,
        fallback_policy=fallback_policy,
    )

    return execute_historical_portfolio(
        prices,
        plan,
        config,
    )


@pytest.fixture
def execution(prices, config):
    return run_execution(prices, config)


@pytest.fixture
def result(execution):
    return analyze_walk_forward(execution)


class TestWalkForwardStructure:
    def test_result_type(self, result):
        assert isinstance(result, WalkForwardResult)

    def test_fold_type(self, result):
        assert isinstance(result.folds[0], WalkForwardFold)

    def test_fold_count(self, result, execution):
        assert result.fold_count == execution.allocation_count

    def test_immutable_result(self, result):
        with pytest.raises(FrozenInstanceError):
            result.final_wealth = 0.0

    def test_immutable_fold(self, result):
        with pytest.raises(FrozenInstanceError):
            result.folds[0].net_return = 0.0

    def test_initial_capital(self, result):
        assert result.initial_capital == 100_000.0

    def test_final_wealth(self, result, execution):
        assert result.final_wealth == execution.final_wealth

    def test_evaluation_start(self, result, execution):
        assert result.evaluation_start == execution.evaluation_start

    def test_evaluation_end(self, result, execution):
        assert result.evaluation_end == execution.evaluation_end

    def test_fold_numbers(self, result):
        assert [fold.fold_number for fold in result.folds] == list(range(1, result.fold_count + 1))

    def test_frame_count(self, result):
        assert len(result.to_frame()) == result.fold_count

    def test_frame_index(self, result):
        assert result.to_frame().index.name == "fold_number"

    def test_target_weights(self, result, execution):
        pd.testing.assert_frame_equal(
            result.target_weights,
            execution.plan.target_weights,
        )

    def test_independent_fold_weights(self, result):
        fold = result.folds[0]
        weights = fold.target_weights
        weights.iloc[0] = 999.0

        assert fold.target_weights.iloc[0] == pytest.approx(1.0 / 3.0)


class TestChronologicalEvaluation:
    @pytest.mark.parametrize(
        "frequency",
        ["daily", "weekly", "monthly", "quarterly", "yearly", "never"],
    )
    def test_all_intervals_evaluated(self, prices, config, frequency):
        current = replace(
            config,
            rebalance_frequency=frequency,
        )

        execution = run_execution(prices, current)
        result = analyze_walk_forward(execution)

        assert result.evaluation_return_count == len(execution.net_returns)

        assert sum(fold.return_count for fold in result.folds) == len(execution.net_returns)

    def test_nonoverlapping_evaluation_intervals(
        self,
        execution,
        result,
    ):
        dates = []

        for fold in result.folds:
            selected = execution.net_returns.loc[fold.evaluation_start : fold.evaluation_end]

            assert len(selected) == fold.return_count

            dates.extend(selected.index.tolist())

        assert dates == execution.net_returns.index.tolist()
        assert len(dates) == len(set(dates))

    @pytest.mark.parametrize(
        "window_type",
        ["rolling", "expanding"],
    )
    def test_training_precedes_evaluation(
        self,
        prices,
        config,
        window_type,
    ):
        current = replace(
            config,
            window_type=window_type,
        )

        result = analyze_walk_forward(run_execution(prices, current))

        for fold in result.folds:
            assert fold.training_start <= fold.training_end
            assert fold.training_end == fold.signal_date
            assert fold.signal_date < fold.execution_date
            assert fold.execution_date < fold.evaluation_start
            assert fold.evaluation_start <= fold.evaluation_end

    @pytest.mark.parametrize("delay", [1, 2, 5, 10])
    def test_delayed_execution(self, prices, config, delay):
        current = replace(
            config,
            execution_delay=delay,
        )

        execution = run_execution(prices, current)
        result = analyze_walk_forward(execution)

        assert result.evaluation_start == prices.index[5 + delay]

    def test_rolling_training_limit(self, result, config):
        assert all(fold.training_return_count <= config.lookback for fold in result.folds)

    def test_expanding_training_history(self, prices, config):
        current = replace(config, window_type="expanding")

        result = analyze_walk_forward(run_execution(prices, current))

        counts = [fold.training_return_count for fold in result.folds]

        assert counts == sorted(set(counts))

    def test_single_buy_and_hold_fold(self, prices, config):
        current = replace(config, rebalance_frequency="never")

        execution = run_execution(prices, current)
        result = analyze_walk_forward(execution)

        assert result.fold_count == 1
        assert result.folds[0].net_return == pytest.approx(execution.total_return)


class TestFinancialAccounting:
    @pytest.mark.parametrize("bps", [0.0, 1.0, 10.0, 100.0])
    def test_compounded_total_return(self, prices, config, bps):
        current = replace(
            config,
            transaction_cost_bps=bps,
        )

        execution = run_execution(prices, current)
        result = analyze_walk_forward(execution)

        assert result.compounded_net_return == pytest.approx(
            execution.total_return,
            abs=1e-10,
        )

    def test_transaction_cost_reconciliation(self, result, execution):
        assert result.total_transaction_cost == pytest.approx(execution.total_transaction_cost)

        assert sum(fold.transaction_cost for fold in result.folds) == pytest.approx(
            execution.total_transaction_cost
        )

    def test_wealth_continuity(self, result):
        for first, second in zip(
            result.folds[:-1],
            result.folds[1:],
            strict=True,
        ):
            assert first.ending_wealth == pytest.approx(second.wealth_before_entry)

    def test_entry_fee_accounting(self, result):
        for fold in result.folds:
            assert (fold.wealth_after_entry + fold.transaction_cost) == pytest.approx(
                fold.wealth_before_entry
            )

    def test_net_return_not_above_market_return(self, result):
        for fold in result.folds:
            assert fold.net_return <= fold.market_return + 1e-12

    def test_zero_cost_market_and_net_returns(self, prices, config):
        current = replace(config, transaction_cost_bps=0.0)

        result = analyze_walk_forward(run_execution(prices, current))

        for fold in result.folds:
            assert fold.net_return == pytest.approx(fold.market_return)

    def test_market_interval_reconciliation(self, execution, result):
        for fold in result.folds:
            returns = execution.market_returns.loc[fold.evaluation_start : fold.evaluation_end]

            expected = (1.0 + returns).prod() - 1.0

            assert fold.market_return == pytest.approx(
                expected,
                abs=1e-10,
            )

    def test_initial_transaction_fee(self, result, execution):
        assert result.folds[0].transaction_cost == pytest.approx(execution.initial_transaction_cost)

    def test_initial_fee_disabled(self, prices, config):
        current = replace(config, charge_initial_allocation=False)

        result = analyze_walk_forward(run_execution(prices, current))

        assert result.folds[0].transaction_cost == 0.0

    def test_terminal_wealth(self, result, execution):
        assert result.folds[-1].ending_wealth == execution.final_wealth


class TestFoldDiagnostics:
    def test_profitable_fold_count(self, result):
        expected = sum(fold.net_return > 0.0 for fold in result.folds)

        assert result.profitable_fold_count == expected

    def test_profitable_frequency(self, result):
        assert result.profitable_fold_frequency == pytest.approx(
            result.profitable_fold_count / result.fold_count
        )

    def test_best_fold(self, result):
        assert result.best_fold.net_return == max(fold.net_return for fold in result.folds)

    def test_worst_fold(self, result):
        assert result.worst_fold.net_return == min(fold.net_return for fold in result.folds)

    def test_no_fallback_for_equal_weight(self, result):
        assert result.fallback_fold_count == 0

    def test_fallback_metadata(self, prices, config):
        generator = np.random.default_rng(123)

        returns = -generator.uniform(
            0.001,
            0.015,
            size=(len(prices) - 1, prices.shape[1]),
        )

        falling = pd.DataFrame(
            np.vstack(
                [
                    np.ones((1, prices.shape[1])),
                    np.cumprod(1.0 + returns, axis=0),
                ]
            )
            * 100.0,
            index=prices.index,
            columns=prices.columns,
        )

        current = replace(
            config,
            method="maximum_sharpe",
        )

        execution = run_execution(
            falling,
            current,
            fallback_policy="minimum_variance",
        )

        result = analyze_walk_forward(execution)

        assert result.fallback_fold_count == result.fold_count

        for fold in result.folds:
            assert fold.used_fallback
            assert fold.requested_method == "maximum_sharpe"
            assert fold.effective_method == "minimum_variance"
            assert fold.fallback_reason is not None


class TestDeterministicExamples:
    def test_exact_daily_fold_returns(self):
        prices = pd.DataFrame(
            {
                "A": [90.0, 95.0, 98.0, 100.0, 110.0, 121.0],
                "B": [90.0, 95.0, 98.0, 100.0, 95.0, 95.0],
            },
            index=pd.bdate_range("2024-01-02", periods=6),
        )

        config = BacktestConfig(
            initial_capital=100_000.0,
            lookback=2,
            min_training_observations=2,
            execution_delay=1,
            rebalance_frequency="daily",
            transaction_cost_bps=0.0,
        )

        result = analyze_walk_forward(run_execution(prices, config))

        assert result.fold_count == 2

        assert result.folds[0].net_return == pytest.approx(0.025)
        assert result.folds[1].net_return == pytest.approx(0.05)

        assert result.final_wealth == pytest.approx(107_625.0)

        assert result.compounded_net_return == pytest.approx(0.07625)

    def test_exact_minimum_history(self, prices, config):
        sample = prices.iloc[: config.minimum_price_observations]

        result = analyze_walk_forward(run_execution(sample, config))

        assert result.fold_count == 1
        assert result.evaluation_return_count == 1


class TestInvalidEvaluation:
    def test_invalid_execution(self):
        with pytest.raises(BacktestValidationError):
            analyze_walk_forward(None)

    def test_empty_allocations(self, execution):
        invalid = replace(execution, allocations=())

        with pytest.raises(BacktestValidationError):
            analyze_walk_forward(invalid)

    def test_missing_allocation(self, execution):
        invalid = replace(
            execution,
            allocations=execution.allocations[:-1],
        )

        with pytest.raises(BacktestValidationError):
            analyze_walk_forward(invalid)

    def test_unsorted_allocations(self, execution):
        invalid = replace(
            execution,
            allocations=execution.allocations[::-1],
        )

        with pytest.raises(BacktestValidationError):
            analyze_walk_forward(invalid)

    @pytest.mark.parametrize(
        ("ending", "starting"),
        [
            (0.0, 100.0),
            (100.0, 0.0),
            (-1.0, 100.0),
            (100.0, -1.0),
            (np.inf, 100.0),
            (100.0, np.nan),
            (1e300, 1e-300),
            (1e-300, 1e300),
        ],
    )
    def test_invalid_fold_wealth(self, ending, starting):
        with pytest.raises(BacktestCalculationError):
            _calculate_fold_return(ending, starting)
