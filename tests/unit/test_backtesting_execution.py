"""Tests for chronological historical portfolio wealth execution."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.allocation import build_allocation_plan
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestDataError,
    BacktestExecutionError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import (
    ExecutedAllocation,
    HistoricalExecutionResult,
    execute_historical_portfolio,
)
from quantscope.portfolio.constraints import PortfolioConstraints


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


def run_execution(prices, config, custom_weights=None):
    """Build and execute an independent historical allocation plan."""
    plan = build_allocation_plan(
        prices,
        config,
        custom_weights=custom_weights,
    )

    return execute_historical_portfolio(
        prices,
        plan,
        config,
    )


class TestExecutionStructure:
    def test_result_type(self, prices, config):
        result = run_execution(prices, config)

        assert isinstance(result, HistoricalExecutionResult)

    def test_allocation_type(self, prices, config):
        result = run_execution(prices, config)

        assert isinstance(result.allocations[0], ExecutedAllocation)

    def test_result_is_frozen(self, prices, config):
        result = run_execution(prices, config)

        with pytest.raises(FrozenInstanceError):
            result.config = None

    def test_asset_order(self, prices, config):
        result = run_execution(prices[["B", "A"]], config)

        assert result.assets == ("B", "A")
        assert result.holdings.columns.tolist() == ["B", "A"]

    def test_wealth_index(self, prices, config):
        result = run_execution(prices, config)

        assert result.wealth.index.equals(prices.index[3:])

    def test_return_index(self, prices, config):
        result = run_execution(prices, config)

        assert result.net_returns.index.equals(prices.index[4:])
        assert result.market_returns.index.equals(prices.index[4:])

    def test_evaluation_dates(self, prices, config):
        result = run_execution(prices, config)

        assert result.evaluation_start == prices.index[3]
        assert result.evaluation_end == prices.index[-1]

    def test_evaluation_count(self, prices, config):
        result = run_execution(prices, config)

        assert result.evaluation_return_count == 2

    def test_history_shapes(self, prices, config):
        result = run_execution(prices, config)

        assert result.holdings.shape == (3, 2)
        assert result.weights.shape == (3, 2)
        assert result.wealth.shape == (3,)
        assert result.net_returns.shape == (2,)


class TestBuyAndHoldExecution:
    def test_initial_investment(self, prices, config):
        result = run_execution(prices, config)

        assert result.initial_capital == 100_000.0
        assert result.initial_invested_wealth == pytest.approx(100_000.0)

        np.testing.assert_allclose(
            result.holdings.iloc[0],
            [50_000.0, 50_000.0],
        )

    def test_exact_wealth_path(self, prices, config):
        result = run_execution(prices, config)

        np.testing.assert_allclose(
            result.wealth,
            [100_000.0, 102_500.0, 108_000.0],
        )

    def test_exact_final_holdings(self, prices, config):
        result = run_execution(prices, config)

        np.testing.assert_allclose(
            result.holdings.iloc[-1],
            [60_500.0, 47_500.0],
        )

    def test_total_return(self, prices, config):
        result = run_execution(prices, config)

        assert result.total_return == pytest.approx(0.08)

    def test_market_returns(self, prices, config):
        result = run_execution(prices, config)

        np.testing.assert_allclose(
            result.market_returns,
            [
                0.025,
                108_000.0 / 102_500.0 - 1.0,
            ],
        )

    def test_net_returns_without_costs(self, prices, config):
        result = run_execution(prices, config)

        np.testing.assert_allclose(
            result.net_returns,
            result.market_returns,
        )

    def test_weight_drift(self, prices, config):
        result = run_execution(prices, config)

        assert result.weights.iloc[1, 0] == pytest.approx(55_000.0 / 102_500.0)

        assert result.weights.iloc[-1, 0] == pytest.approx(60_500.0 / 108_000.0)

    def test_allocation_count(self, prices, config):
        result = run_execution(prices, config)

        assert result.allocation_count == 1
        assert result.rebalance_count == 0

    def test_no_terminal_liquidation(self, prices, config):
        result = run_execution(prices, config)

        assert result.holdings.iloc[-1].sum() > 0.0

        assert result.allocations[-1].execution_date == (prices.index[3])

    def test_custom_weight_buy_and_hold(self, prices, config):
        current = replace(
            config,
            method="custom_weight",
        )

        weights = pd.Series(
            [0.8, 0.2],
            index=["A", "B"],
        )

        result = run_execution(
            prices,
            current,
            custom_weights=weights,
        )

        expected = 80_000.0 * 1.21 + 20_000.0 * 0.95

        assert result.final_wealth == pytest.approx(expected)

    def test_single_asset(self, prices, config):
        result = run_execution(prices[["A"]], config)

        assert result.final_wealth == pytest.approx(121_000.0)
        assert result.total_return == pytest.approx(0.21)


class TestDailyRebalancing:
    def test_exact_daily_rebalanced_wealth(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="daily",
        )

        result = run_execution(prices, current)

        np.testing.assert_allclose(
            result.wealth,
            [100_000.0, 102_500.0, 107_625.0],
        )

    def test_daily_target_weights(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="daily",
        )

        result = run_execution(prices, current)

        np.testing.assert_allclose(
            result.weights.iloc[:2],
            [[0.5, 0.5], [0.5, 0.5]],
        )

    def test_previous_holdings_earn_execution_day_return(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            rebalance_frequency="daily",
        )

        result = run_execution(prices, current)

        transaction = result.allocations[1].transaction

        np.testing.assert_allclose(
            transaction.previous_values,
            [55_000.0, 47_500.0],
        )

        np.testing.assert_allclose(
            transaction.target_values,
            [51_250.0, 51_250.0],
        )

    def test_daily_allocation_count(self, prices, config):
        result = run_execution(
            prices,
            replace(config, rebalance_frequency="daily"),
        )

        assert result.allocation_count == 2
        assert result.rebalance_count == 1

    def test_no_rebalance_at_final_observation(self, prices, config):
        result = run_execution(
            prices,
            replace(config, rebalance_frequency="daily"),
        )

        assert result.allocations[-1].execution_date < prices.index[-1]


class TestTransactionCosts:
    @pytest.mark.parametrize("bps", [0.0, 1.0, 10.0, 100.0])
    def test_initial_fee(self, prices, config, bps):
        current = replace(
            config,
            transaction_cost_bps=bps,
        )

        result = run_execution(prices, current)

        rate = bps / 10_000.0

        expected = 100_000.0 / (1.0 + rate)

        assert result.initial_invested_wealth == pytest.approx(expected)

        assert result.initial_transaction_cost == pytest.approx(expected * rate)

    def test_total_return_includes_initial_fee(self, prices, config):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        expected = 1.08 / 1.001 - 1.0

        assert result.total_return == pytest.approx(expected)

    def test_interval_returns_exclude_initial_fee(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        assert (1.0 + result.net_returns).prod() == pytest.approx(1.08)

    def test_initial_fee_disabled(self, prices, config):
        current = replace(
            config,
            transaction_cost_bps=10.0,
            charge_initial_allocation=False,
        )

        result = run_execution(prices, current)

        assert result.initial_transaction_cost == 0.0
        assert result.final_wealth == pytest.approx(108_000.0)

    def test_rebalance_fees_reduce_wealth(self, prices, config):
        base = replace(
            config,
            rebalance_frequency="daily",
        )

        free = run_execution(prices, base)

        paid = run_execution(
            prices,
            replace(base, transaction_cost_bps=10.0),
        )

        assert paid.final_wealth < free.final_wealth
        assert paid.total_transaction_cost > 0.0
        assert paid.rebalance_transaction_cost > 0.0

    def test_rebalance_fee_accounting(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        for allocation in result.allocations:
            transaction = allocation.transaction

            assert (transaction.wealth_after + transaction.transaction_cost) == pytest.approx(
                transaction.wealth_before
            )

    def test_transaction_cost_history(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        assert result.transaction_costs.sum() == pytest.approx(result.total_transaction_cost)

        assert result.transaction_costs.iloc[-1] == 0.0

    def test_initial_and_rebalance_cost_decomposition(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        assert result.total_transaction_cost == pytest.approx(
            result.initial_transaction_cost + result.rebalance_transaction_cost
        )

    def test_turnover_history(self, prices, config):
        result = run_execution(
            prices,
            replace(config, rebalance_frequency="daily"),
        )

        assert result.gross_turnover.sum() == pytest.approx(result.cumulative_gross_turnover)

    def test_traded_notional(self, prices, config):
        result = run_execution(
            prices,
            replace(config, rebalance_frequency="daily"),
        )

        assert result.total_traded_notional == pytest.approx(107_500.0)

    def test_no_cost_rebalance_of_constant_prices(self, prices, config):
        constant = prices * 0.0 + 100.0

        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
            charge_initial_allocation=False,
        )

        result = run_execution(constant, current)

        assert result.total_transaction_cost == pytest.approx(
            0.0,
            abs=1e-9,
        )

        assert result.final_wealth == pytest.approx(100_000.0)


class TestAccountingInvariants:
    @pytest.mark.parametrize("bps", [0.0, 10.0, 100.0])
    def test_holdings_sum_to_wealth(self, prices, config, bps):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=bps,
        )

        result = run_execution(prices, current)

        np.testing.assert_allclose(
            result.holdings.sum(axis=1),
            result.wealth,
            rtol=1e-12,
        )

    def test_weight_rows_sum_to_one(self, prices, config):
        result = run_execution(prices, config)

        np.testing.assert_allclose(
            result.weights.sum(axis=1),
            1.0,
        )

    def test_all_holdings_nonnegative(self, prices, config):
        result = run_execution(prices, config)

        assert (result.holdings.to_numpy() >= 0.0).all()

    def test_compounded_net_returns(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        reconstructed = result.initial_invested_wealth * (1.0 + result.net_returns).prod()

        assert reconstructed == pytest.approx(result.final_wealth)

    def test_net_return_reflects_transaction_cost(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        result = run_execution(prices, current)

        assert result.net_returns.iloc[0] < result.market_returns.iloc[0]

        assert result.net_returns.iloc[-1] == pytest.approx(result.market_returns.iloc[-1])

    def test_input_prices_not_modified(self, prices, config):
        original = prices.copy(deep=True)

        run_execution(prices, config)

        pd.testing.assert_frame_equal(prices, original)

    def test_repeatable_execution(self, prices, config):
        first = run_execution(prices, config)
        second = run_execution(prices, config)

        pd.testing.assert_series_equal(first.wealth, second.wealth)
        pd.testing.assert_frame_equal(first.weights, second.weights)


class TestExecutionChronology:
    def test_training_returns_not_earned(self, prices, config):
        changed = prices.copy()

        changed.iloc[:3, :] *= 100.0

        original = run_execution(prices, config)
        modified = run_execution(changed, config)

        pd.testing.assert_series_equal(
            original.wealth,
            modified.wealth,
        )

    def test_return_into_initial_execution_not_earned(
        self,
        prices,
        config,
    ):
        changed = prices.copy()

        changed.iloc[2, :] *= 10.0

        original = run_execution(prices, config)
        modified = run_execution(changed, config)

        pd.testing.assert_series_equal(
            original.wealth,
            modified.wealth,
        )

    def test_future_prices_cannot_change_past_wealth(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            rebalance_frequency="daily",
        )

        original = run_execution(prices, current)

        changed = prices.copy()
        changed.iloc[-1, :] *= 2.0

        modified = run_execution(changed, current)

        pd.testing.assert_series_equal(
            original.wealth.iloc[:-1],
            modified.wealth.iloc[:-1],
        )

    def test_delayed_execution_start(self, prices, config):
        current = replace(
            config,
            execution_delay=2,
        )

        result = run_execution(prices, current)

        assert result.evaluation_start == prices.index[4]
        assert result.evaluation_return_count == 1

    def test_exact_minimum_history(self, prices, config):
        sample = prices.iloc[: config.minimum_price_observations]

        result = run_execution(sample, config)

        assert result.evaluation_return_count == 1


class TestTransactionRecords:
    def test_transaction_frame_count(self, prices, config):
        result = run_execution(
            prices,
            replace(config, rebalance_frequency="daily"),
        )

        frame = result.transactions_frame()

        assert len(frame) == result.allocation_count

    def test_transaction_frame_dates(self, prices, config):
        result = run_execution(prices, config)

        frame = result.transactions_frame()

        assert frame.index.name == "execution_date"

        assert frame.index.tolist() == [
            allocation.execution_date for allocation in result.allocations
        ]

    def test_initial_transaction_flag(self, prices, config):
        result = run_execution(prices, config)

        assert result.allocations[0].is_initial

    def test_transaction_execution_position(self, prices, config):
        result = run_execution(prices, config)

        assert result.allocations[0].execution_position == 3

    def test_transaction_strategy_metadata(self, prices, config):
        result = run_execution(prices, config)

        frame = result.transactions_frame()

        assert (frame["requested_method"] == "equal_weight").all()
        assert (frame["effective_method"] == "equal_weight").all()
        assert not frame["used_fallback"].any()


class TestInvalidExecutionRequests:
    def test_invalid_configuration(self, prices, config):
        plan = build_allocation_plan(prices, config)

        with pytest.raises(BacktestConfigurationError):
            execute_historical_portfolio(prices, plan, None)

    def test_invalid_plan_type(self, prices, config):
        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, None, config)

    def test_configuration_mismatch(self, prices, config):
        plan = build_allocation_plan(prices, config)

        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, plan, current)

    def test_asset_mismatch(self, prices, config):
        plan = build_allocation_plan(prices, config)

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(
                prices[["B", "A"]],
                plan,
                config,
            )

    def test_date_mismatch(self, prices, config):
        plan = build_allocation_plan(prices, config)

        changed = prices.copy()

        changed.index = changed.index + pd.Timedelta(days=30)

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(changed, plan, config)

    def test_missing_decision(self, prices, config):
        plan = build_allocation_plan(prices, config)

        invalid = replace(plan, decisions=())

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, config)

    def test_invalid_decision(self, prices, config):
        plan = build_allocation_plan(prices, config)

        invalid = replace(plan, decisions=(None,))

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, config)

    def test_invalid_decision_assets(self, prices, config):
        plan = build_allocation_plan(prices, config)

        decision = replace(
            plan.initial_decision,
            assets=("B", "A"),
        )

        invalid = replace(plan, decisions=(decision,))

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, config)

    def test_invalid_decision_weight_count(self, prices, config):
        plan = build_allocation_plan(prices, config)

        decision = replace(
            plan.initial_decision,
            weight_values=(1.0,),
        )

        invalid = replace(plan, decisions=(decision,))

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, config)

    def test_invalid_weight_sum(self, prices, config):
        plan = build_allocation_plan(prices, config)

        decision = replace(
            plan.initial_decision,
            weight_values=(0.2, 0.2),
        )

        invalid = replace(plan, decisions=(decision,))

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, config)

    def test_constraint_violation(self, prices, config):
        current = replace(
            config,
            constraints=PortfolioConstraints(max_weight=0.60),
        )

        plan = build_allocation_plan(prices, current)

        decision = replace(
            plan.initial_decision,
            weight_values=(0.8, 0.2),
        )

        invalid = replace(plan, decisions=(decision,))

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, current)

    def test_invalid_training_window(self, prices, config):
        plan = build_allocation_plan(prices, config)

        window = replace(
            plan.initial_decision.window,
            training_end_position=3,
        )

        decision = replace(
            plan.initial_decision,
            window=window,
        )

        invalid = replace(plan, decisions=(decision,))

        with pytest.raises(BacktestValidationError):
            execute_historical_portfolio(prices, invalid, config)

    def test_invalid_market_prices(self, prices, config):
        plan = build_allocation_plan(prices, config)

        changed = prices.copy()
        changed.iloc[-1, 0] = 0.0

        with pytest.raises(BacktestDataError):
            execute_historical_portfolio(changed, plan, config)

    def test_market_growth_overflow(self, prices, config):
        plan = build_allocation_plan(prices, config)

        changed = prices.copy()
        changed.iloc[3, 0] = 1e-300
        changed.iloc[4, 0] = 1e300

        with pytest.raises(BacktestExecutionError):
            execute_historical_portfolio(changed, plan, config)
