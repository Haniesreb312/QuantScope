"""Tests for constrained efficient frontier generation."""

import numpy as np
import pandas as pd
import pytest

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.frontier import (
    EfficientFrontierResult,
    generate_efficient_frontier,
)
from quantscope.portfolio.optimization import optimize_maximum_sharpe


@pytest.fixture
def estimates():
    return pd.Series(
        [0.08, 0.14, 0.20],
        index=["A", "B", "C"],
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [
            [0.04, 0.006, 0.004],
            [0.006, 0.09, 0.012],
            [0.004, 0.012, 0.16],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )


@pytest.fixture
def frontier(estimates, covariance):
    return generate_efficient_frontier(
        estimates,
        covariance,
        num_points=15,
    )


class TestEfficientFrontier:
    def test_result_type(self, frontier):
        assert isinstance(
            frontier,
            EfficientFrontierResult,
        )

    def test_point_count(self, frontier):
        assert frontier.point_count == 15
        assert frontier.requested_points == 15

    def test_asset_count(self, frontier):
        assert frontier.asset_count == 3

    def test_point_shape(self, frontier):
        assert frontier.points.shape == (15, 6)

    def test_weight_shape(self, frontier):
        assert frontier.weights.shape == (15, 3)

    def test_portfolio_count(self, frontier):
        assert len(frontier.portfolios) == 15

    def test_expected_columns(self, frontier):
        assert frontier.points.columns.tolist() == [
            "target_return",
            "expected_return",
            "variance",
            "volatility",
            "sharpe_ratio",
            "iterations",
        ]

    def test_asset_labels(self, frontier):
        assert frontier.weights.columns.tolist() == [
            "A",
            "B",
            "C",
        ]

    def test_aligned_indices(self, frontier):
        pd.testing.assert_index_equal(
            frontier.points.index,
            frontier.weights.index,
        )

    def test_minimum_variance_start(self, frontier):
        assert frontier.points.iloc[0]["variance"] == pytest.approx(
            frontier.minimum_variance.variance
        )

    def test_maximum_return_endpoint(self, frontier):
        assert frontier.points.iloc[-1]["expected_return"] == pytest.approx(0.20)

    def test_expected_return_targets(self, frontier):
        np.testing.assert_allclose(
            frontier.points["expected_return"],
            frontier.points["target_return"],
            atol=1e-8,
            rtol=0.0,
        )

    def test_increasing_returns(self, frontier):
        assert (np.diff(frontier.points["expected_return"]) > 0.0).all()

    def test_monotonic_variance(self, frontier):
        assert (np.diff(frontier.points["variance"]) >= -1e-8).all()

    def test_fully_invested(self, frontier):
        np.testing.assert_allclose(
            frontier.weights.sum(axis=1),
            1.0,
            atol=1e-10,
        )

    def test_long_only(self, frontier):
        assert (frontier.weights >= 0.0).all().all()

    def test_independent_expected_returns(
        self,
        frontier,
        estimates,
    ):
        calculated = frontier.weights.to_numpy() @ estimates.to_numpy()

        np.testing.assert_allclose(
            calculated,
            frontier.points["expected_return"],
        )

    def test_independent_variances(
        self,
        frontier,
        covariance,
    ):
        values = frontier.weights.to_numpy()

        calculated = np.einsum(
            "ij,jk,ik->i",
            values,
            covariance.to_numpy(),
            values,
        )

        np.testing.assert_allclose(
            calculated,
            frontier.points["variance"],
        )

    def test_volatility_consistency(self, frontier):
        np.testing.assert_allclose(
            np.sqrt(frontier.points["variance"]),
            frontier.points["volatility"],
        )

    def test_sharpe_consistency(self, frontier):
        np.testing.assert_allclose(
            frontier.points["expected_return"] / frontier.points["volatility"],
            frontier.points["sharpe_ratio"],
        )

    def test_maximum_sharpe_reference(
        self,
        frontier,
        estimates,
        covariance,
    ):
        maximum = optimize_maximum_sharpe(
            estimates,
            covariance,
        )

        assert frontier.points["sharpe_ratio"].max() <= maximum.sharpe_ratio + 1e-6

    def test_full_frontier(self, estimates, covariance):
        result = generate_efficient_frontier(
            estimates,
            covariance,
            num_points=12,
            efficient_only=False,
        )

        assert result.efficient_only is False

        assert result.points.iloc[0]["expected_return"] == pytest.approx(0.08)

        assert result.points.iloc[-1]["expected_return"] == pytest.approx(0.20)

    def test_constrained_frontier(self, estimates, covariance):
        result = generate_efficient_frontier(
            estimates,
            covariance,
            constraints=PortfolioConstraints(
                min_weight=0.10,
                max_weight=0.50,
            ),
            num_points=10,
        )

        assert (result.weights >= 0.10 - 1e-10).all().all()
        assert (result.weights <= 0.50 + 1e-10).all().all()

        assert result.maximum_feasible_return == pytest.approx(0.164)

    def test_custom_risk_free_rate(self, estimates, covariance):
        result = generate_efficient_frontier(
            estimates,
            covariance,
            annual_risk_free_rate=0.03,
            num_points=5,
        )

        np.testing.assert_allclose(
            (result.points["expected_return"] - 0.03) / result.points["volatility"],
            result.points["sharpe_ratio"],
        )

    def test_two_point_frontier(self, estimates, covariance):
        result = generate_efficient_frontier(
            estimates,
            covariance,
            num_points=2,
        )

        assert result.point_count == 2

    def test_equal_expected_returns(self, covariance):
        estimates = pd.Series(
            [0.10, 0.10, 0.10],
            index=["A", "B", "C"],
        )

        result = generate_efficient_frontier(
            estimates,
            covariance,
            num_points=20,
        )

        assert result.point_count == 1

    def test_single_asset(self):
        result = generate_efficient_frontier(
            pd.Series([0.10], index=["A"]),
            pd.DataFrame(
                [[0.04]],
                index=["A"],
                columns=["A"],
            ),
        )

        assert result.point_count == 1
        assert result.weights.iloc[0, 0] == 1.0

    def test_fixed_allocations(self, estimates, covariance):
        result = generate_efficient_frontier(
            estimates,
            covariance,
            constraints=PortfolioConstraints(
                min_weight=1.0 / 3.0,
                max_weight=1.0 / 3.0,
            ),
        )

        assert result.point_count == 1

    def test_zero_covariance(self, estimates, covariance):
        result = generate_efficient_frontier(
            estimates,
            covariance * 0.0,
            num_points=5,
        )

        assert (result.points["volatility"] == 0.0).all()
        assert result.points["sharpe_ratio"].isna().all()

    def test_inputs_not_modified(self, estimates, covariance):
        original_estimates = estimates.copy(deep=True)
        original_covariance = covariance.copy(deep=True)

        generate_efficient_frontier(
            estimates,
            covariance,
            num_points=5,
        )

        pd.testing.assert_series_equal(
            estimates,
            original_estimates,
        )

        pd.testing.assert_frame_equal(
            covariance,
            original_covariance,
        )


class TestFrontierValidation:
    @pytest.mark.parametrize(
        "num_points",
        [0, 1, -1, 501, True, 2.5, "50", None],
    )
    def test_invalid_point_count(
        self,
        estimates,
        covariance,
        num_points,
    ):
        with pytest.raises(PortfolioValidationError):
            generate_efficient_frontier(
                estimates,
                covariance,
                num_points=num_points,
            )

    @pytest.mark.parametrize(
        "value",
        [0, 1, "true", None],
    )
    def test_invalid_efficient_only(
        self,
        estimates,
        covariance,
        value,
    ):
        with pytest.raises(PortfolioValidationError):
            generate_efficient_frontier(
                estimates,
                covariance,
                efficient_only=value,
            )

    @pytest.mark.parametrize(
        "rate",
        [-1.0, np.nan, np.inf, True],
    )
    def test_invalid_risk_free_rate(
        self,
        estimates,
        covariance,
        rate,
    ):
        with pytest.raises(PortfolioValidationError):
            generate_efficient_frontier(
                estimates,
                covariance,
                annual_risk_free_rate=rate,
            )

    def test_infeasible_constraints(
        self,
        estimates,
        covariance,
    ):
        with pytest.raises(PortfolioConstraintError):
            generate_efficient_frontier(
                estimates,
                covariance,
                constraints=PortfolioConstraints(max_weight=0.20),
            )

    def test_invalid_constraint_type(
        self,
        estimates,
        covariance,
    ):
        with pytest.raises(PortfolioValidationError):
            generate_efficient_frontier(
                estimates,
                covariance,
                constraints="invalid",
            )
