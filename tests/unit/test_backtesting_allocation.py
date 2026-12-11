"""Tests for historical allocation planning and chronological isolation."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.allocation import (
    AllocationDecision,
    AllocationPlan,
    build_allocation_plan,
)
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestDataError,
    BacktestResourceError,
    BacktestStrategyError,
)
from quantscope.backtesting.strategies import (
    calculate_strategy_weights,
)
from quantscope.backtesting.windows import extract_training_prices
from quantscope.portfolio.constraints import PortfolioConstraints


@pytest.fixture
def config():
    return BacktestConfig(
        lookback=40,
        min_training_observations=20,
        rebalance_frequency="monthly",
    )


@pytest.fixture
def prices():
    generator = np.random.default_rng(123)

    returns = generator.normal(
        loc=[0.0008, 0.0005, 0.0003],
        scale=[0.015, 0.010, 0.007],
        size=(119, 3),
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
            periods=120,
        ),
        columns=["AAPL", "MSFT", "SPY"],
    )


@pytest.fixture
def custom_weights():
    return pd.Series(
        [0.4, 0.35, 0.25],
        index=["AAPL", "MSFT", "SPY"],
        dtype=np.float64,
    )


class TestAllocationPlanStructure:
    def test_plan_type(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert isinstance(plan, AllocationPlan)
        assert isinstance(
            plan.initial_decision,
            AllocationDecision,
        )

    def test_asset_count(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.asset_count == 3

    def test_asset_order(self, prices, config):
        plan = build_allocation_plan(
            prices[["SPY", "MSFT", "AAPL"]],
            config,
        )

        assert plan.assets == (
            "SPY",
            "MSFT",
            "AAPL",
        )

    def test_decision_count(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.decision_count == plan.schedule.event_count

    def test_plan_is_immutable(self, prices, config):
        plan = build_allocation_plan(prices, config)

        with pytest.raises(FrozenInstanceError):
            plan.assets = ("OTHER",)

    def test_decision_is_immutable(self, prices, config):
        plan = build_allocation_plan(prices, config)

        with pytest.raises(FrozenInstanceError):
            plan.initial_decision.weight_values = (1.0,)

    def test_weight_values_are_tuple(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert isinstance(
            plan.initial_decision.weight_values,
            tuple,
        )

    def test_weights_are_independent(self, prices, config):
        plan = build_allocation_plan(prices, config)

        decision = plan.initial_decision
        weights = decision.weights

        weights.iloc[0] = 999.0

        assert decision.weights.iloc[0] == pytest.approx(1.0 / 3.0)

    def test_first_and_last_decisions(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.initial_decision == plan.decisions[0]
        assert plan.final_decision == plan.decisions[-1]

    def test_initial_training_return_count(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.initial_decision.training_return_count == 20


class TestFixedAllocationPlans:
    @pytest.mark.parametrize(
        "frequency",
        [
            "daily",
            "weekly",
            "monthly",
            "quarterly",
            "yearly",
            "never",
        ],
    )
    def test_equal_weight_allocations(
        self,
        prices,
        config,
        frequency,
    ):
        current = replace(
            config,
            rebalance_frequency=frequency,
        )

        plan = build_allocation_plan(
            prices,
            current,
        )

        np.testing.assert_allclose(
            plan.target_weights.to_numpy(),
            np.full(
                (plan.decision_count, 3),
                1.0 / 3.0,
            ),
        )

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

        plan = build_allocation_plan(
            prices,
            current,
            custom_weights=custom_weights,
        )

        expected = np.tile(
            custom_weights.to_numpy(),
            (plan.decision_count, 1),
        )

        np.testing.assert_allclose(
            plan.target_weights,
            expected,
        )

    def test_buy_and_hold_single_decision(self, prices, config):
        current = replace(
            config,
            rebalance_frequency="never",
        )

        plan = build_allocation_plan(
            prices,
            current,
        )

        assert plan.decision_count == 1

    def test_fixed_strategy_workload(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.estimated_optimization_work == 0


class TestAllocationChronology:
    @pytest.mark.parametrize(
        "delay",
        [1, 2, 5, 10],
    )
    def test_signal_execution_delay(
        self,
        prices,
        config,
        delay,
    ):
        current = replace(
            config,
            execution_delay=delay,
        )

        plan = build_allocation_plan(
            prices,
            current,
        )

        for decision in plan.decisions:
            assert decision.event.execution_delay == delay

            assert decision.signal_date < decision.execution_date

            assert decision.execution_position == decision.event.execution_position

    @pytest.mark.parametrize(
        "window_type",
        ["rolling", "expanding"],
    )
    def test_training_window_ends_at_signal(
        self,
        prices,
        config,
        window_type,
    ):
        current = replace(
            config,
            window_type=window_type,
        )

        plan = build_allocation_plan(
            prices,
            current,
        )

        for decision in plan.decisions:
            assert decision.window.training_end_date == decision.signal_date

            assert decision.window.training_end_date < decision.execution_date

    def test_target_weights_index(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.target_weights.index.equals(plan.schedule.execution_dates)

    def test_target_weights_columns(self, prices, config):
        plan = build_allocation_plan(prices, config)

        assert plan.target_weights.columns.tolist() == prices.columns.tolist()

    def test_allocation_frame_independence(self, prices, config):
        plan = build_allocation_plan(prices, config)

        frame = plan.target_weights
        frame.iloc[0, 0] = 999.0

        assert plan.target_weights.iloc[0, 0] == pytest.approx(1.0 / 3.0)

    def test_chronological_frame(self, prices, config):
        plan = build_allocation_plan(prices, config)

        frame = plan.to_frame()

        assert len(frame) == plan.decision_count

        assert (frame["training_end_date"] == frame["signal_date"]).all()

        assert (frame["signal_date"] < frame["execution_date"]).all()


class TestOptimizedAllocationPlans:
    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimized_allocations(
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

        plan = build_allocation_plan(
            prices,
            current,
        )

        np.testing.assert_allclose(
            plan.target_weights.sum(axis=1),
            np.ones(plan.decision_count),
            atol=1e-10,
        )

        assert (plan.target_weights.to_numpy() >= 0.0).all()

        assert (plan.target_weights.to_numpy() <= 0.70 + 1e-10).all()

    def test_optimized_workload(self, prices, config):
        current = replace(
            config,
            method="minimum_variance",
        )

        plan = build_allocation_plan(
            prices,
            current,
        )

        expected = plan.decision_count * current.lookback * plan.asset_count**2

        assert plan.estimated_optimization_work == expected

    def test_optimization_workload_limit(
        self,
        prices,
        config,
        monkeypatch,
    ):
        current = replace(
            config,
            method="minimum_variance",
        )

        monkeypatch.setattr(
            "quantscope.backtesting.config.MAX_OPTIMIZATION_WORK",
            1,
        )

        with pytest.raises(BacktestResourceError):
            build_allocation_plan(prices, current)

    def test_independent_strategy_equivalence(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            method="minimum_variance",
        )

        plan = build_allocation_plan(prices, current)

        for decision in plan.decisions:
            training = extract_training_prices(
                prices,
                decision.window,
            )

            expected = calculate_strategy_weights(
                training,
                current,
            )

            np.testing.assert_allclose(
                decision.weights.to_numpy(),
                expected.to_numpy(),
                atol=1e-10,
            )

    def test_infeasible_optimized_constraints(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            method="minimum_variance",
            constraints=PortfolioConstraints(
                max_weight=0.20,
            ),
        )

        with pytest.raises(
            BacktestStrategyError,
            match="Allocation failed at signal",
        ):
            build_allocation_plan(prices, current)


class TestLookAheadBiasPrevention:
    @pytest.mark.parametrize(
        "window_type",
        ["rolling", "expanding"],
    )
    def test_future_prices_do_not_change_earlier_allocations(
        self,
        prices,
        config,
        window_type,
    ):
        current = replace(
            config,
            method="minimum_variance",
            window_type=window_type,
        )

        original = build_allocation_plan(
            prices,
            current,
        )

        boundary = original.decisions[2].event.signal_position

        changed = prices.copy(deep=True)

        changed.iloc[
            boundary + 1 :,
            0,
        ] *= 10.0

        modified = build_allocation_plan(
            changed,
            current,
        )

        for first, second in zip(
            original.decisions[:3],
            modified.decisions[:3],
            strict=True,
        ):
            np.testing.assert_allclose(
                first.weights,
                second.weights,
                atol=1e-10,
            )

    def test_future_execution_price_is_not_a_strategy_input(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            method="minimum_variance",
        )

        first = build_allocation_plan(
            prices,
            current,
        )

        changed = prices.copy(deep=True)

        execution = first.initial_decision.execution_position

        changed.iloc[execution, 0] *= 100.0

        second = build_allocation_plan(
            changed,
            current,
        )

        np.testing.assert_allclose(
            first.initial_decision.weights,
            second.initial_decision.weights,
            atol=1e-10,
        )

    def test_optimizer_receives_chronological_windows(
        self,
        prices,
        config,
    ):
        received_dates = []

        def observe(training, current, custom_weights=None):
            received_dates.append(training.index[-1])

            return pd.Series(
                np.full(3, 1.0 / 3.0),
                index=training.columns,
            )

        with patch(
            "quantscope.backtesting.allocation.calculate_strategy_weights",
            side_effect=observe,
        ):
            plan = build_allocation_plan(
                prices,
                config,
            )

        assert received_dates == (plan.schedule.signal_dates.tolist())

    def test_future_date_extension_preserves_existing_decisions(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            method="minimum_variance",
        )

        partial = build_allocation_plan(
            prices.iloc[:80],
            current,
        )

        complete = build_allocation_plan(
            prices,
            current,
        )

        for earlier, later in zip(
            partial.decisions,
            complete.decisions[: partial.decision_count],
            strict=True,
        ):
            assert earlier.signal_date == later.signal_date

            np.testing.assert_allclose(
                earlier.weights,
                later.weights,
                atol=1e-10,
            )

    def test_input_prices_not_modified(self, prices, config):
        original = prices.copy(deep=True)

        build_allocation_plan(prices, config)

        pd.testing.assert_frame_equal(
            prices,
            original,
        )


class TestInvalidAllocationRequests:
    def test_missing_custom_weights(self, prices, config):
        current = replace(
            config,
            method="custom_weight",
        )

        with pytest.raises(BacktestStrategyError):
            build_allocation_plan(prices, current)

    def test_unexpected_custom_weights(
        self,
        prices,
        config,
        custom_weights,
    ):
        with pytest.raises(BacktestStrategyError):
            build_allocation_plan(
                prices,
                config,
                custom_weights=custom_weights,
            )

    def test_insufficient_history(self, prices, config):
        with pytest.raises(BacktestDataError):
            build_allocation_plan(
                prices.iloc[:10],
                config,
            )
