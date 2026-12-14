"""Configuration for financial machine learning and volatility forecasting."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

MAX_FORECAST_HORIZON = 252
MAX_FEATURE_WINDOW = 252
MAX_HISTORICAL_OBSERVATIONS = 50_000
MAX_FEATURE_WINDOWS = 10

SUPPORTED_PRICE_FIELDS = (
    "adjusted_close",
    "close",
)


def _validate_integer(
    name: str,
    value: object,
    minimum: int,
    maximum: int,
) -> int:
    """Validate a bounded integer configuration parameter."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer.")

    result = int(value)

    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return result


def _validate_fraction(
    name: str,
    value: object,
) -> float:
    """Validate a finite fraction strictly between zero and one."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number.")

    result = float(value)

    if not np.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError(f"{name} must be strictly between zero and one.")

    return result


@dataclass(frozen=True, slots=True)
class MLConfig:
    """Immutable configuration for volatility forecasting experiments."""

    forecast_horizon: int = 21

    periods_per_year: int = 252

    feature_windows: tuple[int, ...] = (5, 10, 21, 63)

    train_fraction: float = 0.60

    validation_fraction: float = 0.20

    min_train_samples: int = 126

    min_evaluation_samples: int = 30

    ewma_decay: float = 0.94

    random_seed: int = 42

    price_field: str = "adjusted_close"

    def __post_init__(self):
        horizon = _validate_integer(
            "Forecast horizon",
            self.forecast_horizon,
            1,
            MAX_FORECAST_HORIZON,
        )

        periods = _validate_integer(
            "Periods per year",
            self.periods_per_year,
            1,
            1_000_000,
        )

        if not isinstance(self.feature_windows, tuple):
            raise ValueError("Feature windows must be a tuple.")

        if not 1 <= len(self.feature_windows) <= MAX_FEATURE_WINDOWS:
            raise ValueError("Invalid number of feature windows.")

        windows = tuple(
            _validate_integer(
                "Feature window",
                window,
                2,
                MAX_FEATURE_WINDOW,
            )
            for window in self.feature_windows
        )

        if len(set(windows)) != len(windows):
            raise ValueError("Feature windows must be unique.")

        if tuple(sorted(windows)) != windows:
            raise ValueError("Feature windows must be strictly increasing.")

        train = _validate_fraction(
            "Training fraction",
            self.train_fraction,
        )

        validation = _validate_fraction(
            "Validation fraction",
            self.validation_fraction,
        )

        if train + validation >= 1.0:
            raise ValueError("Training and validation fractions must leave a test set.")

        min_train = _validate_integer(
            "Minimum training samples",
            self.min_train_samples,
            2,
            MAX_HISTORICAL_OBSERVATIONS,
        )

        min_eval = _validate_integer(
            "Minimum evaluation samples",
            self.min_evaluation_samples,
            1,
            MAX_HISTORICAL_OBSERVATIONS,
        )

        decay = _validate_fraction(
            "EWMA decay",
            self.ewma_decay,
        )

        seed = _validate_integer(
            "Random seed",
            self.random_seed,
            0,
            2**32 - 1,
        )

        if not isinstance(self.price_field, str) or self.price_field not in SUPPORTED_PRICE_FIELDS:
            raise ValueError("Unsupported price field.")

        object.__setattr__(self, "forecast_horizon", horizon)
        object.__setattr__(self, "periods_per_year", periods)
        object.__setattr__(self, "feature_windows", windows)
        object.__setattr__(self, "train_fraction", train)
        object.__setattr__(self, "validation_fraction", validation)
        object.__setattr__(self, "min_train_samples", min_train)
        object.__setattr__(self, "min_evaluation_samples", min_eval)
        object.__setattr__(self, "ewma_decay", decay)
        object.__setattr__(self, "random_seed", seed)

    @property
    def test_fraction(self) -> float:
        """Return the remaining chronological test fraction."""
        return 1.0 - self.train_fraction - self.validation_fraction

    @property
    def maximum_feature_window(self) -> int:
        """Return the longest historical feature window."""
        return max(self.feature_windows)

    @property
    def minimum_feature_observations(self) -> int:
        """Return the observations required for one complete feature row."""
        return self.maximum_feature_window + 1

    @property
    def minimum_supervised_observations(self) -> int:
        """Return the observations required for one labeled feature row."""
        return self.minimum_feature_observations + self.forecast_horizon

    def validate_observation_count(
        self,
        observation_count: int,
    ) -> int:
        """Validate historical dataset size."""
        return _validate_integer(
            "Historical observation count",
            observation_count,
            self.minimum_supervised_observations,
            MAX_HISTORICAL_OBSERVATIONS,
        )
