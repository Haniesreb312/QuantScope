"""Tests for explicit historical optimization fallback policies."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.allocation import (
    NO_POSITIVE_EXCESS_RETURN,
    build_allocation_plan,
    validate_fallback_policy,
)
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestResourceError,
    BacktestStrategyError,
)
from quantscope.backtesting.strategies import (
    calculate_strategy_weights,
)
from quantscope.backtesting.windows import extract_training_prices
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import PortfolioOptimizationError


@pytest.fixture
def config():
    return BacktestConfig(
        method="maximum_sharpe",
        lookback=20,
        min_training_observations=10,
        rebalance_frequency="monthly",
        constraints=PortfolioConstraints(max_weight=0.60),
    )


@pytest.fixture
def falling_prices():
    generator = np.random.default_rng(42)

    returns = -generator.uniform(
        low=0.001,
        high=0.025,
        size=(59, 3),
    )

    values = np.vstack(
        [
            np.ones((1, 3)),
            np.cumprod(1.0 + returns, axis=0),
        ]
    )

    return pd.DataFrame(
        values * 100.0,
        index=pd.bdate_range("2024-01-02", periods=60),
        columns=["AAPL", "MSFT", "SPY"],
    )


@pytest.fixture
def rising_prices():
    generator = np.random.default_rng(123)

    returns = generator.uniform(
        low=0.001,
        high=0.025,
        size=(59, 3),
    )

    values = np.vstack(
        [
            np.ones((1, 3)),
            np.cumprod(1.0 + returns, axis=0),
        ]
    )

    return pd.DataFrame(
        values * 100.0,
        index=pd.bdate_range("2024-01-02", periods=60),
        columns=["AAPL", "MSFT", "SPY"],
    )


class TestFallbackPolicyValidation:
    @pytest.mark.parametrize(
        "policy",
        ["raise", "minimum_variance"],
    )
    def test_supported_policy(self, config, policy):
        validate_fallback_policy(policy, config)

    @pytest.mark.parametrize(
        "policy",
        [None, False, 1, [], {}, "unknown", "equal_weight"],
    )
    def test_invalid_policy(self, config, policy):
        with pytest.raises(BacktestConfigurationError):
            validate_fallback_policy(policy, config)

    @pytest.mark.parametrize(
        "method",
        ["equal_weight", "custom_weight", "minimum_variance"],
    )
    def test_unsupported_strategy(self, config, method):
        current = replace(config, method=method)

        with pytest.raises(BacktestConfigurationError):
            validate_fallback_policy(
                "minimum_variance",
                current,
            )


class TestStrictOptimization:
    def test_default_policy_raises(self, falling_prices, config):
        with pytest.raises(
            BacktestStrategyError,
            match="positive expected excess return",
        ):
            build_allocation_plan(
                falling_prices,
                config,
            )

    def test_explicit_strict_policy_raises(
        self,
        falling_prices,
        config,
    ):
        with pytest.raises(BacktestStrategyError):
            build_allocation_plan(
                falling_prices,
                config,
                fallback_policy="raise",
            )


class TestMinimumVarianceFallback:
    def test_falling_market_completes(self, falling_prices, config):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        assert plan.decision_count > 0
        assert plan.fallback_count == plan.decision_count

    def test_fallback_policy_recorded(self, falling_prices, config):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        assert plan.fallback_policy == "minimum_variance"

    def test_requested_method_preserved(self, falling_prices, config):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        assert plan.config.method == "maximum_sharpe"

        for decision in plan.decisions:
            assert decision.requested_method == "maximum_sharpe"
            assert decision.effective_method == "minimum_variance"
            assert decision.used_fallback

    def test_fallback_reason_recorded(self, falling_prices, config):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        for decision in plan.fallback_decisions:
            assert decision.fallback_reason == NO_POSITIVE_EXCESS_RETURN

    def test_constraints_preserved(self, falling_prices, config):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        weights = plan.target_weights.to_numpy()

        assert (weights >= 0.0).all()
        assert (weights <= 0.60 + 1e-10).all()

        np.testing.assert_allclose(
            weights.sum(axis=1),
            1.0,
            atol=1e-10,
        )

    def test_equivalent_to_independent_minimum_variance(
        self,
        falling_prices,
        config,
    ):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        minimum_variance = replace(
            config,
            method="minimum_variance",
        )

        for decision in plan.decisions:
            training = extract_training_prices(
                falling_prices,
                decision.window,
            )

            expected = calculate_strategy_weights(
                training,
                minimum_variance,
            )

            np.testing.assert_allclose(
                decision.weights.to_numpy(),
                expected.to_numpy(),
                atol=1e-10,
            )

    def test_fallback_metadata_frame(self, falling_prices, config):
        plan = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        frame = plan.to_frame()

        assert frame["used_fallback"].all()

        assert (frame["requested_method"] == "maximum_sharpe").all()

        assert (frame["effective_method"] == "minimum_variance").all()

        assert frame["fallback_reason"].notna().all()

    def test_future_prices_cannot_change_initial_fallback(
        self,
        falling_prices,
        config,
    ):
        original = build_allocation_plan(
            falling_prices,
            config,
            fallback_policy="minimum_variance",
        )

        changed = falling_prices.copy(deep=True)

        boundary = original.initial_decision.event.signal_position

        changed.iloc[boundary + 1 :, 0] *= 2.0

        modified = build_allocation_plan(
            changed,
            config,
            fallback_policy="minimum_variance",
        )

        assert original.initial_decision.used_fallback
        assert modified.initial_decision.used_fallback

        np.testing.assert_allclose(
            original.initial_decision.weights,
            modified.initial_decision.weights,
            atol=1e-10,
        )


class TestSuccessfulPrimaryOptimization:
    def test_positive_market_does_not_use_fallback(
        self,
        rising_prices,
        config,
    ):
        plan = build_allocation_plan(
            rising_prices,
            config,
            fallback_policy="minimum_variance",
        )

        assert plan.fallback_count == 0
        assert plan.fallback_decisions == ()

        for decision in plan.decisions:
            assert decision.effective_method == "maximum_sharpe"
            assert decision.fallback_reason is None

    def test_successful_weights_match_strict_policy(
        self,
        rising_prices,
        config,
    ):
        strict = build_allocation_plan(
            rising_prices,
            config,
        )

        optional = build_allocation_plan(
            rising_prices,
            config,
            fallback_policy="minimum_variance",
        )

        pd.testing.assert_frame_equal(
            strict.target_weights,
            optional.target_weights,
        )

    def test_fallback_workload_reservation(
        self,
        rising_prices,
        config,
    ):
        strict = build_allocation_plan(
            rising_prices,
            config,
        )

        optional = build_allocation_plan(
            rising_prices,
            config,
            fallback_policy="minimum_variance",
        )

        assert optional.estimated_optimization_work == strict.estimated_optimization_work * 2

    def test_fallback_workload_limit(
        self,
        rising_prices,
        config,
        monkeypatch,
    ):
        strict = build_allocation_plan(
            rising_prices,
            config,
        )

        monkeypatch.setattr(
            "quantscope.backtesting.config.MAX_OPTIMIZATION_WORK",
            strict.estimated_optimization_work,
        )

        with pytest.raises(BacktestResourceError):
            build_allocation_plan(
                rising_prices,
                config,
                fallback_policy="minimum_variance",
            )


class TestUnrelatedFailures:
    def test_unrelated_optimizer_failure_not_hidden(
        self,
        rising_prices,
        config,
    ):
        def fail(*args, **kwargs):
            try:
                raise PortfolioOptimizationError("Synthetic optimizer convergence failure.")
            except PortfolioOptimizationError as exc:
                raise BacktestStrategyError("Allocation failed.") from exc

        with (
            patch(
                "quantscope.backtesting.allocation.calculate_strategy_weights",
                side_effect=fail,
            ) as optimizer,
            pytest.raises(BacktestStrategyError),
        ):
            build_allocation_plan(
                rising_prices,
                config,
                fallback_policy="minimum_variance",
            )

        assert optimizer.call_count == 1

    def test_same_message_without_optimizer_cause(
        self,
        rising_prices,
        config,
    ):
        with (
            patch(
                "quantscope.backtesting.allocation.calculate_strategy_weights",
                side_effect=BacktestStrategyError(NO_POSITIVE_EXCESS_RETURN),
            ) as optimizer,
            pytest.raises(BacktestStrategyError),
        ):
            build_allocation_plan(
                rising_prices,
                config,
                fallback_policy="minimum_variance",
            )

        assert optimizer.call_count == 1

    def test_failed_fallback_remains_error(
        self,
        falling_prices,
        config,
    ):
        def fail(training, current, custom_weights=None):
            if current.method == "maximum_sharpe":
                try:
                    raise PortfolioOptimizationError(NO_POSITIVE_EXCESS_RETURN)
                except PortfolioOptimizationError as exc:
                    raise BacktestStrategyError("Maximum Sharpe unavailable.") from exc

            raise BacktestStrategyError("Synthetic minimum-variance failure.")

        with (
            patch(
                "quantscope.backtesting.allocation.calculate_strategy_weights",
                side_effect=fail,
            ) as optimizer,
            pytest.raises(
                BacktestStrategyError,
                match="Synthetic minimum-variance failure",
            ),
        ):
            build_allocation_plan(
                falling_prices,
                config,
                fallback_policy="minimum_variance",
            )

        assert optimizer.call_count == 2

    def test_infeasible_constraints_not_relaxed(
        self,
        rising_prices,
        config,
    ):
        current = replace(
            config,
            constraints=PortfolioConstraints(max_weight=0.20),
        )

        with pytest.raises(BacktestStrategyError):
            build_allocation_plan(
                rising_prices,
                current,
                fallback_policy="minimum_variance",
            )
