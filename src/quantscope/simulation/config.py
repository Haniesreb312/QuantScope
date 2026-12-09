"""Configuration and computational limits for financial simulations."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from quantscope.simulation.exceptions import (
    SimulationConfigurationError,
    SimulationResourceError,
)

SimulationMethod = Literal["gbm", "historical_bootstrap"]
SimulationStrategy = Literal["constant_weight", "buy_and_hold"]
SimulationPriceField = Literal["close", "adjusted_close"]

DEFAULT_SIMULATIONS = 10_000
DEFAULT_HORIZON = 252
DEFAULT_PERIODS_PER_YEAR = 252
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_RANDOM_SEED = 42
DEFAULT_BATCH_SIZE = 1_000

MAX_SIMULATIONS = 100_000
MAX_HORIZON = 2_520
MAX_ASSETS = 100
MAX_BATCH_SIZE = 10_000
MAX_RANDOM_SEED = 2**64 - 1

# Limits on stored portfolio paths and generated asset observations.
MAX_WEALTH_VALUES = 5_000_000
MAX_ASSET_SIMULATION_VALUES = 100_000_000
MAX_BATCH_ASSET_VALUES = 2_000_000

SUPPORTED_METHODS = ("gbm", "historical_bootstrap")
SUPPORTED_STRATEGIES = ("constant_weight", "buy_and_hold")
SUPPORTED_PRICE_FIELDS = ("close", "adjusted_close")


def _validate_integer(
    value: int,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    """Validate an integer configuration parameter."""
    if isinstance(value, (bool, np.bool_)):
        raise SimulationConfigurationError(f"{name} must be an integer.")

    if not isinstance(value, (int, np.integer)):
        raise SimulationConfigurationError(f"{name} must be an integer.")

    validated = int(value)

    if not minimum <= validated <= maximum:
        raise SimulationConfigurationError(f"{name} must be between {minimum} and {maximum}.")

    return validated


def _validate_real(value: float, name: str) -> float:
    """Validate a finite real-valued configuration parameter."""
    if isinstance(value, (bool, np.bool_)):
        raise SimulationConfigurationError(f"{name} must be a real number.")

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise SimulationConfigurationError(f"{name} must be a real number.")

    try:
        validated = float(value)
    except (OverflowError, ValueError) as exc:
        raise SimulationConfigurationError(f"{name} cannot be represented as a float.") from exc

    if not np.isfinite(validated):
        raise SimulationConfigurationError(f"{name} must be finite.")

    return validated


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Immutable configuration for portfolio Monte Carlo simulations.

    Horizon is expressed in return observation periods.

    The configured batch size is an upper bound. The effective batch
    size may be reduced according to the asset count and memory budget.
    """

    method: SimulationMethod = "gbm"
    strategy: SimulationStrategy = "constant_weight"

    num_simulations: int = DEFAULT_SIMULATIONS
    horizon: int = DEFAULT_HORIZON
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR

    initial_capital: float = DEFAULT_INITIAL_CAPITAL
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    target_return: float = 0.0

    seed: int | None = DEFAULT_RANDOM_SEED
    batch_size: int = DEFAULT_BATCH_SIZE

    price_field: SimulationPriceField = "adjusted_close"

    def __post_init__(self) -> None:
        """Validate all configuration parameters."""
        if not isinstance(self.method, str) or self.method not in SUPPORTED_METHODS:
            raise SimulationConfigurationError(f"Unsupported simulation method: {self.method!r}.")

        if not isinstance(self.strategy, str) or self.strategy not in SUPPORTED_STRATEGIES:
            raise SimulationConfigurationError(
                f"Unsupported portfolio strategy: {self.strategy!r}."
            )

        if not isinstance(self.price_field, str) or self.price_field not in SUPPORTED_PRICE_FIELDS:
            raise SimulationConfigurationError(f"Unsupported price field: {self.price_field!r}.")

        num_simulations = _validate_integer(
            self.num_simulations,
            "num_simulations",
            1,
            MAX_SIMULATIONS,
        )

        horizon = _validate_integer(
            self.horizon,
            "horizon",
            1,
            MAX_HORIZON,
        )

        periods_per_year = _validate_integer(
            self.periods_per_year,
            "periods_per_year",
            1,
            1_000_000,
        )

        batch_size = _validate_integer(
            self.batch_size,
            "batch_size",
            1,
            MAX_BATCH_SIZE,
        )

        initial_capital = _validate_real(
            self.initial_capital,
            "initial_capital",
        )

        confidence_level = _validate_real(
            self.confidence_level,
            "confidence_level",
        )

        target_return = _validate_real(
            self.target_return,
            "target_return",
        )

        if initial_capital <= 0.0:
            raise SimulationConfigurationError("Initial capital must be positive.")

        if not 0.0 < confidence_level < 1.0:
            raise SimulationConfigurationError(
                "Confidence level must be strictly between zero and one."
            )

        if target_return < -1.0:
            raise SimulationConfigurationError("Target return cannot be below -100%.")

        seed = self.seed

        if seed is not None:
            seed = _validate_integer(
                seed,
                "seed",
                0,
                MAX_RANDOM_SEED,
            )

        wealth_values = num_simulations * (horizon + 1)

        if wealth_values > MAX_WEALTH_VALUES:
            raise SimulationResourceError(
                "Requested simulation exceeds the portfolio wealth "
                f"storage limit of {MAX_WEALTH_VALUES:,} values."
            )

        object.__setattr__(
            self,
            "num_simulations",
            num_simulations,
        )
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(
            self,
            "periods_per_year",
            periods_per_year,
        )
        object.__setattr__(self, "batch_size", batch_size)
        object.__setattr__(
            self,
            "initial_capital",
            initial_capital,
        )
        object.__setattr__(
            self,
            "confidence_level",
            confidence_level,
        )
        object.__setattr__(
            self,
            "target_return",
            target_return,
        )
        object.__setattr__(self, "seed", seed)

    @property
    def horizon_years(self) -> float:
        """Return the simulation horizon expressed in years."""
        return self.horizon / self.periods_per_year

    @property
    def wealth_shape(self) -> tuple[int, int]:
        """Return the portfolio wealth matrix dimensions."""
        return self.num_simulations, self.horizon + 1

    @property
    def wealth_value_count(self) -> int:
        """Return the number of stored portfolio wealth values."""
        return self.num_simulations * (self.horizon + 1)

    @property
    def wealth_memory_bytes(self) -> int:
        """Return memory required by one float64 wealth matrix."""
        return self.wealth_value_count * np.dtype(np.float64).itemsize

    def validate_asset_count(self, asset_count: int) -> int:
        """Validate asset count and total simulation workload."""
        validated = _validate_integer(
            asset_count,
            "asset_count",
            1,
            MAX_ASSETS,
        )

        total_values = self.num_simulations * self.horizon * validated

        if total_values > MAX_ASSET_SIMULATION_VALUES:
            raise SimulationResourceError(
                "Requested simulation exceeds the asset observation "
                f"limit of {MAX_ASSET_SIMULATION_VALUES:,} values."
            )

        return validated

    def effective_batch_size(self, asset_count: int) -> int:
        """Return a batch size compatible with the resource budget."""
        validated = self.validate_asset_count(asset_count)

        values_per_path = self.horizon * validated

        maximum_batch = MAX_BATCH_ASSET_VALUES // values_per_path

        if maximum_batch < 1:
            raise SimulationResourceError(
                "A single simulation path exceeds the batch resource limit."
            )

        return min(
            self.batch_size,
            self.num_simulations,
            maximum_batch,
        )

    def estimate_batch_memory_bytes(
        self,
        asset_count: int,
    ) -> int:
        """Estimate memory for one float64 asset simulation batch."""
        batch_size = self.effective_batch_size(asset_count)

        return batch_size * self.horizon * int(asset_count) * np.dtype(np.float64).itemsize
