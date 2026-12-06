"""Tests for portfolio risk decomposition."""

import numpy as np
import pandas as pd
import pytest

from quantscope.analytics.dependence import calculate_portfolio_volatility
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.risk_contribution import (
    RiskContributionResult,
    analyze_risk_contributions,
)


@pytest.fixture
def weights():
    return pd.Series(
        [0.60, 0.40],
        index=["A", "B"],
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [
            [0.04, 0.006],
            [0.006, 0.09],
        ],
        index=["A", "B"],
        columns=["A", "B"],
    )


@pytest.fixture
def result(weights, covariance):
    return analyze_risk_contributions(
        weights,
        covariance,
    )


class TestRiskContribution:
    def test_result_type(self, result):
        assert isinstance(
            result,
            RiskContributionResult,
        )

    def test_asset_count(self, result):
        assert result.asset_count == 2

    def test_contribution_shape(self, result):
        assert result.contributions.shape == (2, 6)

    def test_asset_labels(self, result):
        assert result.contributions.index.tolist() == [
            "A",
            "B",
        ]

    def test_portfolio_variance(self, result):
        assert result.portfolio_variance == pytest.approx(0.03168)

    def test_portfolio_volatility(self, result):
        assert result.portfolio_volatility == pytest.approx(np.sqrt(0.03168))

    def test_independent_volatility(
        self,
        result,
        weights,
        covariance,
    ):
        expected = calculate_portfolio_volatility(
            weights,
            covariance,
        )

        assert result.portfolio_volatility == pytest.approx(expected)

    def test_asset_volatilities(self, result):
        np.testing.assert_allclose(
            result.contributions["asset_volatility"],
            [0.20, 0.30],
        )

    def test_marginal_contributions(
        self,
        result,
        covariance,
        weights,
    ):
        expected = (covariance.to_numpy() @ weights.to_numpy()) / result.portfolio_volatility

        np.testing.assert_allclose(
            result.contributions["marginal_risk_contribution"],
            expected,
        )

    def test_component_contribution_identity(self, result):
        expected = (
            result.contributions["weight"] * result.contributions["marginal_risk_contribution"]
        )

        np.testing.assert_allclose(
            result.contributions["component_risk_contribution"],
            expected,
        )

    def test_component_contributions_sum(self, result):
        total = result.contributions["component_risk_contribution"].sum()

        assert total == pytest.approx(result.portfolio_volatility)

    def test_percentage_contributions_sum(self, result):
        total = result.contributions["percentage_risk_contribution"].sum()

        assert total == pytest.approx(1.0)

    def test_variance_contributions_sum(self, result):
        total = result.contributions["variance_contribution"].sum()

        assert total == pytest.approx(result.portfolio_variance)

    def test_weighted_asset_volatility(self, result):
        assert result.weighted_asset_volatility == pytest.approx(0.24)

    def test_diversification_ratio(self, result):
        expected = 0.24 / np.sqrt(0.03168)

        assert result.diversification_ratio == pytest.approx(expected)

    def test_concentration_index(self, result):
        assert result.concentration_index == pytest.approx(0.52)

    def test_effective_asset_count(self, result):
        assert result.effective_asset_count == pytest.approx(1.0 / 0.52)

    def test_largest_weight(self, result):
        assert result.largest_weight == pytest.approx(0.60)

    def test_equal_weight_concentration(self, covariance):
        weights = pd.Series(
            [0.50, 0.50],
            index=["A", "B"],
        )

        result = analyze_risk_contributions(
            weights,
            covariance,
        )

        assert result.effective_asset_count == pytest.approx(2.0)

    def test_single_asset(self):
        result = analyze_risk_contributions(
            pd.Series([1.0], index=["A"]),
            pd.DataFrame(
                [[0.04]],
                index=["A"],
                columns=["A"],
            ),
        )

        assert result.diversification_ratio == pytest.approx(1.0)
        assert result.effective_asset_count == pytest.approx(1.0)

        assert result.contributions.iloc[0]["percentage_risk_contribution"] == pytest.approx(1.0)

    def test_zero_weight_asset(self, covariance):
        weights = pd.Series(
            [1.0, 0.0],
            index=["A", "B"],
        )

        result = analyze_risk_contributions(
            weights,
            covariance,
        )

        assert (
            result.contributions.loc[
                "B",
                "percentage_risk_contribution",
            ]
            == 0.0
        )

    def test_negative_risk_contribution(self):
        covariance = pd.DataFrame(
            [
                [0.04, -0.02],
                [-0.02, 0.09],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        weights = pd.Series(
            [0.90, 0.10],
            index=["A", "B"],
        )

        result = analyze_risk_contributions(
            weights,
            covariance,
        )

        assert (
            result.contributions.loc[
                "B",
                "percentage_risk_contribution",
            ]
            < 0.0
        )

        assert result.contributions["percentage_risk_contribution"].sum() == pytest.approx(1.0)

    def test_zero_volatility(self, weights, covariance):
        result = analyze_risk_contributions(
            weights,
            covariance * 0.0,
        )

        assert result.portfolio_volatility == 0.0
        assert result.diversification_ratio is None

        assert result.contributions["percentage_risk_contribution"].isna().all()

    def test_covariance_reordering(self, weights, covariance):
        first = analyze_risk_contributions(
            weights,
            covariance,
        )

        second = analyze_risk_contributions(
            weights,
            covariance.loc[
                ["B", "A"],
                ["B", "A"],
            ],
        )

        pd.testing.assert_frame_equal(
            first.contributions,
            second.contributions,
        )

    def test_covariance_scaling(self, weights, covariance):
        first = analyze_risk_contributions(
            weights,
            covariance,
        )

        second = analyze_risk_contributions(
            weights,
            covariance * 100.0,
        )

        assert second.portfolio_volatility == pytest.approx(first.portfolio_volatility * 10.0)

        np.testing.assert_allclose(
            first.contributions["percentage_risk_contribution"],
            second.contributions["percentage_risk_contribution"],
        )

    def test_inputs_not_modified(self, weights, covariance):
        original_weights = weights.copy(deep=True)
        original_covariance = covariance.copy(deep=True)

        analyze_risk_contributions(
            weights,
            covariance,
        )

        pd.testing.assert_series_equal(
            weights,
            original_weights,
        )

        pd.testing.assert_frame_equal(
            covariance,
            original_covariance,
        )


class TestRiskContributionValidation:
    def test_invalid_weight_total(self, covariance):
        weights = pd.Series(
            [0.40, 0.40],
            index=["A", "B"],
        )

        with pytest.raises(PortfolioConstraintError):
            analyze_risk_contributions(
                weights,
                covariance,
            )

    def test_mismatched_asset_labels(self, covariance):
        weights = pd.Series(
            [0.50, 0.50],
            index=["A", "C"],
        )

        with pytest.raises(PortfolioValidationError):
            analyze_risk_contributions(
                weights,
                covariance,
            )

    def test_invalid_covariance_type(self, weights):
        with pytest.raises(PortfolioValidationError):
            analyze_risk_contributions(
                weights,
                np.eye(2),
            )

    def test_indefinite_covariance(self, weights):
        covariance = pd.DataFrame(
            [
                [0.04, 0.10],
                [0.10, 0.04],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        with pytest.raises(PortfolioValidationError):
            analyze_risk_contributions(
                weights,
                covariance,
            )
