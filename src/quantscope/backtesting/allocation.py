"""Historical portfolio allocation decisions and execution planning."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestStrategyError,
)
from quantscope.backtesting.schedule import (
    RebalanceEvent,
    RebalanceSchedule,
    build_rebalance_schedule,
)
from quantscope.backtesting.strategies import (
    calculate_strategy_weights,
)
from quantscope.backtesting.validation import (
    validate_backtest_config,
    validate_backtest_prices,
)
from quantscope.backtesting.windows import (
    EstimationWindow,
    build_estimation_window,
    extract_training_prices,
)
from quantscope.portfolio.exceptions import PortfolioOptimizationError

FallbackPolicy = Literal["raise", "minimum_variance"]

SUPPORTED_FALLBACK_POLICIES = (
    "raise",
    "minimum_variance",
)

NO_POSITIVE_EXCESS_RETURN = "No feasible portfolio has positive expected excess return."


@dataclass(frozen=True, slots=True)
class AllocationDecision:
    """Portfolio allocation calculated at one historical signal."""

    event: RebalanceEvent
    window: EstimationWindow
    assets: tuple[str, ...]
    weight_values: tuple[float, ...]
    requested_method: str
    effective_method: str
    fallback_reason: str | None = None

    @property
    def weights(self) -> pd.Series:
        """Return an independent labeled allocation."""
        return pd.Series(
            self.weight_values,
            index=pd.Index(self.assets, name="symbol"),
            name="weight",
            dtype=np.float64,
        )

    @property
    def signal_date(self) -> pd.Timestamp:
        """Return the historical signal date."""
        return self.event.signal_date

    @property
    def execution_date(self) -> pd.Timestamp:
        """Return the historical execution date."""
        return self.event.execution_date

    @property
    def execution_position(self) -> int:
        """Return the execution observation position."""
        return self.event.execution_position

    @property
    def training_return_count(self) -> int:
        """Return the number of returns used for the decision."""
        return self.window.training_return_count

    @property
    def used_fallback(self) -> bool:
        """Return whether an alternative allocation method was used."""
        return self.requested_method != self.effective_method


@dataclass(frozen=True, slots=True)
class AllocationPlan:
    """Historical portfolio decisions awaiting simulated execution."""

    config: BacktestConfig
    schedule: RebalanceSchedule
    assets: tuple[str, ...]
    decisions: tuple[AllocationDecision, ...]
    estimated_optimization_work: int
    fallback_policy: FallbackPolicy = "raise"

    @property
    def asset_count(self) -> int:
        """Return the number of portfolio assets."""
        return len(self.assets)

    @property
    def decision_count(self) -> int:
        """Return the number of allocation decisions."""
        return len(self.decisions)

    @property
    def initial_decision(self) -> AllocationDecision:
        """Return the initial historical allocation."""
        return self.decisions[0]

    @property
    def final_decision(self) -> AllocationDecision:
        """Return the last historical allocation."""
        return self.decisions[-1]

    @property
    def fallback_count(self) -> int:
        """Return the number of fallback allocation decisions."""
        return sum(decision.used_fallback for decision in self.decisions)

    @property
    def fallback_decisions(self) -> tuple[AllocationDecision, ...]:
        """Return all decisions that used an alternative method."""
        return tuple(decision for decision in self.decisions if decision.used_fallback)

    @property
    def target_weights(self) -> pd.DataFrame:
        """Return target weights indexed by execution date."""
        return pd.DataFrame(
            [decision.weight_values for decision in self.decisions],
            index=self.schedule.execution_dates,
            columns=pd.Index(
                self.assets,
                name="symbol",
            ),
            dtype=np.float64,
        )

    def to_frame(self) -> pd.DataFrame:
        """Return allocation chronology and strategy information."""
        frame = self.schedule.to_frame()

        frame["training_start_date"] = [
            decision.window.training_start_date for decision in self.decisions
        ]

        frame["training_end_date"] = [
            decision.window.training_end_date for decision in self.decisions
        ]

        frame["training_return_count"] = [
            decision.training_return_count for decision in self.decisions
        ]

        frame["requested_method"] = [decision.requested_method for decision in self.decisions]

        frame["effective_method"] = [decision.effective_method for decision in self.decisions]

        frame["used_fallback"] = [decision.used_fallback for decision in self.decisions]

        frame["fallback_reason"] = [decision.fallback_reason for decision in self.decisions]

        return frame


def validate_fallback_policy(
    policy: object,
    config: BacktestConfig,
) -> None:
    """Validate an explicit historical optimization fallback policy."""
    config = validate_backtest_config(config)

    if not isinstance(policy, str) or policy not in SUPPORTED_FALLBACK_POLICIES:
        raise BacktestConfigurationError("fallback_policy must be raise or minimum_variance.")

    if policy == "minimum_variance" and config.method != "maximum_sharpe":
        raise BacktestConfigurationError(
            "The minimum_variance fallback is only supported for maximum_sharpe backtesting."
        )


def _is_positive_excess_return_failure(
    error: BacktestStrategyError,
) -> bool:
    """Identify the specific unsupported maximum-Sharpe condition."""
    cause = error.__cause__

    return isinstance(cause, PortfolioOptimizationError) and str(cause) == NO_POSITIVE_EXCESS_RETURN


def _calculate_historical_weights(
    training_prices: pd.DataFrame,
    config: BacktestConfig,
    custom_weights: pd.Series | None,
    fallback_policy: FallbackPolicy,
) -> tuple[pd.Series, str, str | None]:
    """Calculate allocations with an explicitly authorized fallback."""
    try:
        weights = calculate_strategy_weights(
            training_prices,
            config,
            custom_weights=custom_weights,
        )

        return weights, config.method, None

    except BacktestStrategyError as exc:
        if (
            fallback_policy != "minimum_variance"
            or config.method != "maximum_sharpe"
            or not _is_positive_excess_return_failure(exc)
        ):
            raise

        fallback_config = replace(
            config,
            method="minimum_variance",
        )

        weights = calculate_strategy_weights(
            training_prices,
            fallback_config,
        )

        return (
            weights,
            "minimum_variance",
            NO_POSITIVE_EXCESS_RETURN,
        )


def build_allocation_plan(
    prices: pd.DataFrame,
    config: BacktestConfig,
    custom_weights: pd.Series | None = None,
    *,
    fallback_policy: FallbackPolicy = "raise",
) -> AllocationPlan:
    """Construct historical allocation decisions without future inputs.

    Every decision uses an independent price window ending at its
    signal observation.

    The optional minimum-variance fallback applies only to the
    existing maximum-Sharpe optimizer's positive-excess-return
    limitation. Other optimization failures remain explicit errors.
    """
    config = validate_backtest_config(config)

    validate_fallback_policy(
        fallback_policy,
        config,
    )

    validated = validate_backtest_prices(
        prices,
        config,
    )

    assets = tuple(validated.columns.tolist())

    if config.method == "custom_weight":
        if custom_weights is None:
            raise BacktestStrategyError("Custom-weight allocation requires custom_weights.")

    elif custom_weights is not None:
        raise BacktestStrategyError("custom_weights is only supported by custom_weight.")

    schedule = build_rebalance_schedule(
        validated.index,
        config,
    )

    maximum_training_returns = schedule.final_event.signal_position

    if config.window_type == "rolling":
        maximum_training_returns = min(
            maximum_training_returns,
            config.lookback,
        )

    estimated_work = config.validate_optimization_workload(
        asset_count=len(assets),
        rebalance_count=schedule.event_count,
        maximum_training_observations=(maximum_training_returns),
    )

    if fallback_policy == "minimum_variance":
        from quantscope.backtesting.config import (
            MAX_OPTIMIZATION_WORK,
        )
        from quantscope.backtesting.exceptions import (
            BacktestResourceError,
        )

        # Reserve capacity for a second optimization at every event.
        estimated_work *= 2

        if estimated_work > MAX_OPTIMIZATION_WORK:
            raise BacktestResourceError(
                "Estimated optimization workload including fallback "
                f"exceeds {MAX_OPTIMIZATION_WORK:,} covariance work units."
            )

    decisions = []

    for event in schedule.events:
        window = build_estimation_window(
            validated.index,
            event.signal_position,
            config,
        )

        training_prices = extract_training_prices(
            validated,
            window,
        )

        try:
            weights, effective_method, reason = _calculate_historical_weights(
                training_prices,
                config,
                custom_weights,
                fallback_policy,
            )

        except BacktestStrategyError as exc:
            raise BacktestStrategyError(
                f"Allocation failed at signal {event.signal_date.date()}: {exc}"
            ) from exc

        decision = AllocationDecision(
            event=event,
            window=window,
            assets=assets,
            weight_values=tuple(float(value) for value in weights.to_numpy()),
            requested_method=config.method,
            effective_method=effective_method,
            fallback_reason=reason,
        )

        decisions.append(decision)

    return AllocationPlan(
        config=config,
        schedule=schedule,
        assets=assets,
        decisions=tuple(decisions),
        estimated_optimization_work=estimated_work,
        fallback_policy=fallback_policy,
    )
