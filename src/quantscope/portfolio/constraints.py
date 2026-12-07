"""Allocation constraints for fully invested long-only portfolios."""

from dataclasses import dataclass

import pandas as pd

from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.validation import (
    WEIGHT_TOLERANCE,
    validate_real_number,
    validate_weights,
)


@dataclass(frozen=True, slots=True)
class PortfolioConstraints:
    """Uniform minimum and maximum asset allocation constraints."""

    min_weight: float = 0.0
    max_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate allocation boundaries."""
        minimum = validate_real_number(
            self.min_weight,
            "Minimum weight",
        )

        maximum = validate_real_number(
            self.max_weight,
            "Maximum weight",
        )

        if minimum < 0.0:
            raise PortfolioConstraintError("Minimum weight cannot be negative.")

        if maximum > 1.0:
            raise PortfolioConstraintError("Maximum weight cannot exceed one.")

        if minimum > maximum:
            raise PortfolioConstraintError("Minimum weight cannot exceed maximum weight.")

        object.__setattr__(self, "min_weight", minimum)
        object.__setattr__(self, "max_weight", maximum)

    def validate_feasibility(
        self,
        asset_count: int,
    ) -> None:
        """Check whether the constraints permit full investment."""
        if isinstance(asset_count, bool) or not isinstance(asset_count, int) or asset_count < 1:
            raise PortfolioValidationError("Asset count must be a positive integer.")

        minimum_total = asset_count * self.min_weight
        maximum_total = asset_count * self.max_weight

        if minimum_total > 1.0 + WEIGHT_TOLERANCE:
            raise PortfolioConstraintError("Combined minimum allocations exceed available capital.")

        if maximum_total < 1.0 - WEIGHT_TOLERANCE:
            raise PortfolioConstraintError("Combined maximum allocations prevent full investment.")

    def bounds(
        self,
        asset_count: int,
    ) -> tuple[tuple[float, float], ...]:
        """Return allocation bounds for numerical optimization."""
        self.validate_feasibility(asset_count)

        return tuple((self.min_weight, self.max_weight) for _ in range(asset_count))

    def validate(self, weights: pd.Series) -> pd.Series:
        """Validate a portfolio against allocation constraints."""
        validated = validate_weights(weights)

        self.validate_feasibility(len(validated))

        if (validated < self.min_weight - WEIGHT_TOLERANCE).any():
            raise PortfolioConstraintError("An asset allocation is below the minimum weight.")

        if (validated > self.max_weight + WEIGHT_TOLERANCE).any():
            raise PortfolioConstraintError("An asset allocation exceeds the maximum weight.")

        return validated
