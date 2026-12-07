"""Equal-weight and custom-weight portfolio construction."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.validation import (
    validate_assets,
    validate_real_number,
    validate_weights,
)


def create_equal_weight_portfolio(
    assets: Sequence[str],
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Construct a fully invested equal-weight portfolio."""
    validated_assets = validate_assets(assets)

    if constraints is None:
        constraints = PortfolioConstraints()

    constraints.validate_feasibility(len(validated_assets))

    weights = pd.Series(
        np.full(
            len(validated_assets),
            1.0 / len(validated_assets),
            dtype="float64",
        ),
        index=validated_assets,
        name="weight",
    )

    return constraints.validate(weights)


def create_custom_weight_portfolio(
    allocations: Mapping[str, float] | pd.Series,
    assets: Sequence[str] | None = None,
    constraints: PortfolioConstraints | None = None,
) -> pd.Series:
    """Construct a portfolio using explicitly specified weights."""
    if isinstance(allocations, pd.Series):
        weights = allocations.copy()

    elif isinstance(allocations, Mapping):
        validated_assets = validate_assets(list(allocations.keys()))

        values = [
            validate_real_number(
                allocations[asset],
                f"Weight for {asset}",
            )
            for asset in validated_assets
        ]

        weights = pd.Series(
            values,
            index=validated_assets,
            dtype="float64",
            name="weight",
        )

    else:
        raise PortfolioValidationError("Allocations must be a mapping or pandas Series.")

    if constraints is None:
        constraints = PortfolioConstraints()

    validated = validate_weights(
        weights,
        assets=assets,
    )

    return constraints.validate(validated)


def calculate_capital_allocation(
    weights: pd.Series,
    total_capital: float,
) -> pd.Series:
    """Convert portfolio weights into monetary allocations."""
    validated = validate_weights(weights)

    capital = validate_real_number(
        total_capital,
        "Total capital",
    )

    if capital <= 0.0:
        raise PortfolioConstraintError("Total portfolio capital must be positive.")

    allocations = validated * capital
    allocations.name = "capital_allocation"

    return allocations
