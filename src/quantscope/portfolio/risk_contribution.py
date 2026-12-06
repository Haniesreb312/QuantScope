"""Portfolio risk decomposition and diversification measurements."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.portfolio.exceptions import PortfolioCalculationError
from quantscope.portfolio.optimization import validate_covariance_matrix
from quantscope.portfolio.validation import validate_weights


@dataclass(frozen=True, slots=True)
class RiskContributionResult:
    """Portfolio risk decomposition and concentration statistics."""

    contributions: pd.DataFrame

    portfolio_variance: float
    portfolio_volatility: float

    weighted_asset_volatility: float
    diversification_ratio: float | None

    concentration_index: float
    effective_asset_count: float
    largest_weight: float

    @property
    def asset_count(self) -> int:
        """Return the number of assets in the portfolio."""
        return len(self.contributions)


def analyze_risk_contributions(
    weights: pd.Series,
    covariance: pd.DataFrame,
) -> RiskContributionResult:
    """Decompose annualized portfolio volatility by asset."""
    validated_weights = validate_weights(weights)

    aligned_covariance = validate_covariance_matrix(
        covariance,
        assets=validated_weights.index.tolist(),
    )

    values = validated_weights.to_numpy()
    matrix = aligned_covariance.to_numpy()

    with np.errstate(over="ignore", invalid="ignore"):
        covariance_exposure = matrix @ values

        variance = float(values @ covariance_exposure)

    if not np.isfinite(variance) or not np.isfinite(covariance_exposure).all():
        raise PortfolioCalculationError("Portfolio risk decomposition is not finite.")

    covariance_scale = max(
        float(np.abs(matrix).max()),
        np.finfo(float).tiny,
    )

    if variance < -1e-10 * covariance_scale:
        raise PortfolioCalculationError("Portfolio variance cannot be negative.")

    variance = max(variance, 0.0)
    volatility = float(np.sqrt(variance))

    individual_variances = np.diag(matrix)

    if (individual_variances < -1e-10 * covariance_scale).any():
        raise PortfolioCalculationError("Individual asset variances cannot be negative.")

    individual_volatilities = np.sqrt(np.maximum(individual_variances, 0.0))

    weighted_volatility = float(values @ individual_volatilities)

    variance_contributions = values * covariance_exposure

    diversification_ratio = None

    if volatility > 0.0:
        with np.errstate(over="ignore", invalid="ignore"):
            marginal_risk = covariance_exposure / volatility

            component_risk = values * marginal_risk

            percentage_risk = component_risk / volatility

            diversification_ratio = weighted_volatility / volatility

        if not np.isfinite(
            np.concatenate(
                [
                    marginal_risk,
                    component_risk,
                    percentage_risk,
                    [diversification_ratio],
                ]
            )
        ).all():
            raise PortfolioCalculationError("Risk contributions are not finite.")

        if not np.isclose(
            component_risk.sum(),
            volatility,
            rtol=1e-8,
            atol=0.0,
        ):
            raise PortfolioCalculationError(
                "Risk contributions do not reconcile with portfolio volatility."
            )

        if not np.isclose(
            percentage_risk.sum(),
            1.0,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise PortfolioCalculationError("Percentage risk contributions do not sum to one.")

    else:
        # Marginal and percentage volatility contributions
        # are undefined when total portfolio volatility is zero.
        marginal_risk = np.full(len(values), np.nan)
        component_risk = np.full(len(values), np.nan)
        percentage_risk = np.full(len(values), np.nan)

    concentration_index = float(values @ values)

    effective_asset_count = 1.0 / concentration_index

    contributions = pd.DataFrame(
        {
            "weight": values,
            "asset_volatility": individual_volatilities,
            "variance_contribution": variance_contributions,
            "marginal_risk_contribution": marginal_risk,
            "component_risk_contribution": component_risk,
            "percentage_risk_contribution": percentage_risk,
        },
        index=validated_weights.index,
    )

    return RiskContributionResult(
        contributions=contributions,
        portfolio_variance=variance,
        portfolio_volatility=volatility,
        weighted_asset_volatility=weighted_volatility,
        diversification_ratio=diversification_ratio,
        concentration_index=concentration_index,
        effective_asset_count=effective_asset_count,
        largest_weight=float(values.max()),
    )
