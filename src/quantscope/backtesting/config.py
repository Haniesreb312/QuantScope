"""Configuration and computational limits for historical backtesting."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestResourceError,
)
from quantscope.portfolio.constraints import PortfolioConstraints

BacktestMethod = Literal[
    "equal_weight",
    "custom_weight",
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
]

WindowType = Literal["rolling", "expanding"]

RebalanceFrequency = Literal[
    "daily",
    "weekly",
    "monthly",
    "quarterly",
    "yearly",
    "never",
]

BacktestPriceField = Literal["close", "adjusted_close"]

ExpectedReturnMethod = Literal[
    "historical_mean",
    "exponential",
]

SUPPORTED_METHODS = (
    "equal_weight",
    "custom_weight",
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
)

SUPPORTED_WINDOWS = ("rolling", "expanding")

SUPPORTED_FREQUENCIES = (
    "daily",
    "weekly",
    "monthly",
    "quarterly",
    "yearly",
    "never",
)

SUPPORTED_PRICE_FIELDS = ("close", "adjusted_close")

SUPPORTED_RETURN_METHODS = (
    "historical_mean",
    "exponential",
)

OPTIMIZED_METHODS = (
    "minimum_variance",
    "maximum_sharpe",
    "target_return",
)

DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_LOOKBACK = 252
DEFAULT_MIN_TRAINING_OBSERVATIONS = 60
DEFAULT_PERIODS_PER_YEAR = 252
DEFAULT_TRANSACTION_COST_BPS = 10.0
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_EXECUTION_DELAY = 1

MAX_ASSETS = 100
MAX_HISTORICAL_OBSERVATIONS = 50_000
MAX_LOOKBACK = 10_000
MAX_REBALANCE_EVENTS = 10_000
MAX_ASSET_OBSERVATIONS = 5_000_000
MAX_EXECUTION_DELAY = 20
MAX_OPTIMIZATION_WORK = 100_000_000


def _validate_integer(
    value: object,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    """Validate an integer configuration parameter."""
    if isinstance(value, (bool, np.bool_)):
        raise BacktestConfigurationError(f"{name} must be an integer.")

    if not isinstance(value, (int, np.integer)):
        raise BacktestConfigurationError(f"{name} must be an integer.")

    result = int(value)

    if not minimum <= result <= maximum:
        raise BacktestConfigurationError(f"{name} must be between {minimum} and {maximum}.")

    return result


def _validate_real(
    value: object,
    name: str,
) -> float:
    """Validate a finite real-valued configuration parameter."""
    if isinstance(value, (bool, np.bool_)):
        raise BacktestConfigurationError(f"{name} must be a real number.")

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise BacktestConfigurationError(f"{name} must be a real number.")

    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise BacktestConfigurationError(f"{name} cannot be represented as a float.") from exc

    if not np.isfinite(result):
        raise BacktestConfigurationError(f"{name} must be finite.")

    return result


def _validate_choice(
    value: object,
    name: str,
    choices: tuple[str, ...],
) -> None:
    """Validate a supported configuration choice."""
    if not isinstance(value, str) or value not in choices:
        supported = ", ".join(choices)

        raise BacktestConfigurationError(f"{name} must be one of: {supported}.")


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Immutable historical strategy backtesting configuration.

    Training window lengths are expressed in return observations.
    Execution delay is measured in historical price observations.

    Transaction costs are proportional to executed traded notional.
    One basis point equals 0.0001 in decimal rate terms.
    """

    method: BacktestMethod = "equal_weight"

    initial_capital: float = DEFAULT_INITIAL_CAPITAL

    window_type: WindowType = "rolling"

    lookback: int = DEFAULT_LOOKBACK

    min_training_observations: int = DEFAULT_MIN_TRAINING_OBSERVATIONS

    rebalance_frequency: RebalanceFrequency = "monthly"

    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS

    charge_initial_allocation: bool = True

    execution_delay: int = DEFAULT_EXECUTION_DELAY

    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR

    annual_risk_free_rate: float = 0.0

    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL

    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)

    expected_return_method: ExpectedReturnMethod = "historical_mean"

    exponential_span: int = 60

    target_return: float | None = None

    price_field: BacktestPriceField = "adjusted_close"

    def __post_init__(self) -> None:
        """Validate all configuration parameters."""
        _validate_choice(
            self.method,
            "method",
            SUPPORTED_METHODS,
        )

        _validate_choice(
            self.window_type,
            "window_type",
            SUPPORTED_WINDOWS,
        )

        _validate_choice(
            self.rebalance_frequency,
            "rebalance_frequency",
            SUPPORTED_FREQUENCIES,
        )

        _validate_choice(
            self.expected_return_method,
            "expected_return_method",
            SUPPORTED_RETURN_METHODS,
        )

        _validate_choice(
            self.price_field,
            "price_field",
            SUPPORTED_PRICE_FIELDS,
        )

        capital = _validate_real(
            self.initial_capital,
            "initial_capital",
        )

        if capital <= 0.0:
            raise BacktestConfigurationError("initial_capital must be positive.")

        object.__setattr__(
            self,
            "initial_capital",
            capital,
        )

        lookback = _validate_integer(
            self.lookback,
            "lookback",
            2,
            MAX_LOOKBACK,
        )

        minimum = _validate_integer(
            self.min_training_observations,
            "min_training_observations",
            2,
            MAX_LOOKBACK,
        )

        if minimum > lookback:
            raise BacktestConfigurationError("min_training_observations cannot exceed lookback.")

        object.__setattr__(self, "lookback", lookback)

        object.__setattr__(
            self,
            "min_training_observations",
            minimum,
        )

        cost = _validate_real(
            self.transaction_cost_bps,
            "transaction_cost_bps",
        )

        if not 0.0 <= cost < 10_000.0:
            raise BacktestConfigurationError("transaction_cost_bps must be in [0, 10000).")

        object.__setattr__(
            self,
            "transaction_cost_bps",
            cost,
        )

        if not isinstance(
            self.charge_initial_allocation,
            (bool, np.bool_),
        ):
            raise BacktestConfigurationError("charge_initial_allocation must be boolean.")

        object.__setattr__(
            self,
            "charge_initial_allocation",
            bool(self.charge_initial_allocation),
        )

        delay = _validate_integer(
            self.execution_delay,
            "execution_delay",
            1,
            MAX_EXECUTION_DELAY,
        )

        object.__setattr__(
            self,
            "execution_delay",
            delay,
        )

        frequency = _validate_integer(
            self.periods_per_year,
            "periods_per_year",
            1,
            1_000_000,
        )

        object.__setattr__(
            self,
            "periods_per_year",
            frequency,
        )

        risk_free_rate = _validate_real(
            self.annual_risk_free_rate,
            "annual_risk_free_rate",
        )

        if risk_free_rate <= -1.0:
            raise BacktestConfigurationError("annual_risk_free_rate must be greater than -1.")

        object.__setattr__(
            self,
            "annual_risk_free_rate",
            risk_free_rate,
        )

        confidence = _validate_real(
            self.confidence_level,
            "confidence_level",
        )

        if not 0.0 < confidence < 1.0:
            raise BacktestConfigurationError("confidence_level must be strictly between 0 and 1.")

        object.__setattr__(
            self,
            "confidence_level",
            confidence,
        )

        if not isinstance(
            self.constraints,
            PortfolioConstraints,
        ):
            raise BacktestConfigurationError("constraints must be PortfolioConstraints.")

        span = _validate_integer(
            self.exponential_span,
            "exponential_span",
            2,
            MAX_LOOKBACK,
        )

        object.__setattr__(
            self,
            "exponential_span",
            span,
        )

        if self.method == "target_return":
            if self.target_return is None:
                raise BacktestConfigurationError(
                    "target_return is required for target-return optimization."
                )

            target = _validate_real(
                self.target_return,
                "target_return",
            )

            object.__setattr__(
                self,
                "target_return",
                target,
            )

        elif self.target_return is not None:
            raise BacktestConfigurationError(
                "target_return is only supported by the target_return method."
            )

    @property
    def transaction_cost_rate(self) -> float:
        """Return the decimal transaction cost rate."""
        return self.transaction_cost_bps / 10_000.0

    @property
    def requires_optimization(self) -> bool:
        """Return whether the selected method requires optimization."""
        return self.method in OPTIMIZED_METHODS

    @property
    def is_buy_and_hold(self) -> bool:
        """Return whether subsequent rebalancing is disabled."""
        return self.rebalance_frequency == "never"

    @property
    def minimum_price_observations(self) -> int:
        """Minimum prices required for training, execution, and evaluation."""
        return self.min_training_observations + self.execution_delay + 2

    def validate_workload(
        self,
        asset_count: int,
        observation_count: int,
    ) -> int:
        """Validate historical data workload and return its value count."""
        assets = _validate_integer(
            asset_count,
            "asset_count",
            1,
            MAX_ASSETS,
        )

        observations = _validate_integer(
            observation_count,
            "observation_count",
            1,
            MAX_HISTORICAL_OBSERVATIONS,
        )

        if observations < self.minimum_price_observations:
            raise BacktestConfigurationError(
                "Insufficient historical observations for training, "
                "execution delay, and out-of-sample evaluation."
            )

        value_count = assets * observations

        if value_count > MAX_ASSET_OBSERVATIONS:
            raise BacktestResourceError(
                f"Historical asset observation workload exceeds {MAX_ASSET_OBSERVATIONS:,} values."
            )

        return value_count

    def validate_rebalance_count(
        self,
        rebalance_count: int,
    ) -> int:
        """Validate the number of scheduled portfolio allocations."""
        count = _validate_integer(
            rebalance_count,
            "rebalance_count",
            1,
            MAX_REBALANCE_EVENTS,
        )

        if self.is_buy_and_hold and count != 1:
            raise BacktestConfigurationError("Buy-and-hold requires exactly one allocation event.")

        return count

    def validate_optimization_workload(
        self,
        asset_count: int,
        rebalance_count: int,
        maximum_training_observations: int,
    ) -> int:
        """Validate a conservative covariance-calculation workload proxy."""
        assets = _validate_integer(
            asset_count,
            "asset_count",
            1,
            MAX_ASSETS,
        )

        events = self.validate_rebalance_count(rebalance_count)

        training = _validate_integer(
            maximum_training_observations,
            "maximum_training_observations",
            self.min_training_observations,
            MAX_HISTORICAL_OBSERVATIONS,
        )

        if not self.requires_optimization:
            return 0

        work = events * training * assets**2

        if work > MAX_OPTIMIZATION_WORK:
            raise BacktestResourceError(
                "Estimated optimization workload exceeds "
                f"{MAX_OPTIMIZATION_WORK:,} covariance work units."
            )

        return work
