"""Tests for constrained numerical portfolio optimization."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioOptimizationError,
    PortfolioValidationError,
)
from quantscope.portfolio.optimization import (
    PortfolioOptimizationResult,
    calculate_feasible_return_range,
    optimize_maximum_sharpe,
    optimize_minimum_variance,
    optimize_target_return,
    validate_covariance_matrix,
)


@pytest.fixture
def expected_returns():
    return pd.Series(
        [0.10, 0.20],
        index=["A", "B"],
    )


@pytest.fixture
def covariance():
    return pd.DataFrame(
        [
            [0.04, 0.0],
            [0.0, 0.09],
        ],
        index=["A", "B"],
        columns=["A", "B"],
    )


@pytest.fixture
def three_asset_returns():
    return pd.Series(
        [0.08, 0.14, 0.20],
        index=["A", "B", "C"],
    )


@pytest.fixture
def three_asset_covariance():
    return pd.DataFrame(
        [
            [0.04, 0.006, 0.004],
            [0.006, 0.09, 0.012],
            [0.004, 0.012, 0.16],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )


class TestCovarianceValidation:
    def test_valid_covariance(self, covariance):
        result = validate_covariance_matrix(covariance)

        pd.testing.assert_frame_equal(
            result,
            covariance,
        )

    def test_label_reordering(self, covariance):
        result = validate_covariance_matrix(
            covariance,
            assets=["B", "A"],
        )

        assert result.index.tolist() == ["B", "A"]
        assert result.columns.tolist() == ["B", "A"]
        assert result.iloc[0, 0] == pytest.approx(0.09)

    def test_input_not_modified(self, covariance):
        original = covariance.copy(deep=True)

        validate_covariance_matrix(covariance)

        pd.testing.assert_frame_equal(
            covariance,
            original,
        )

    def test_invalid_type(self):
        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(np.eye(2))

    def test_empty_matrix(self):
        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(pd.DataFrame())

    def test_mismatched_labels(self, covariance):
        covariance.index = ["A", "C"]

        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance)

    def test_missing_requested_asset(self, covariance):
        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(
                covariance,
                assets=["A", "C"],
            )

    def test_duplicate_labels(self, covariance):
        covariance.columns = ["A", "A"]

        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance)

    def test_asymmetric_matrix(self, covariance):
        covariance.loc["A", "B"] = 0.03

        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance)

    def test_indefinite_matrix(self):
        covariance = pd.DataFrame(
            [
                [0.04, 0.10],
                [0.10, 0.04],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance)

    @pytest.mark.parametrize(
        "value",
        [np.nan, np.inf, -np.inf],
    )
    def test_nonfinite_values(self, covariance, value):
        covariance.iloc[0, 0] = value

        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance)

    def test_string_matrix(self, covariance):
        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance.astype(str))

    def test_boolean_matrix(self, covariance):
        with pytest.raises(PortfolioValidationError):
            validate_covariance_matrix(covariance.astype(bool))

    def test_singular_psd_matrix_allowed(self):
        covariance = pd.DataFrame(
            [
                [0.04, 0.04],
                [0.04, 0.04],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        result = validate_covariance_matrix(covariance)

        np.testing.assert_allclose(result, covariance)

    def test_eigenvalue_failure(self, covariance):
        with (
            patch(
                "quantscope.portfolio.optimization.np.linalg.eigvalsh",
                side_effect=np.linalg.LinAlgError,
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            validate_covariance_matrix(covariance)


class TestFeasibleReturnRange:
    def test_unrestricted_range(self, expected_returns):
        minimum, maximum = calculate_feasible_return_range(expected_returns)

        assert minimum == pytest.approx(0.10)
        assert maximum == pytest.approx(0.20)

    def test_constrained_range(self, expected_returns):
        minimum, maximum = calculate_feasible_return_range(
            expected_returns,
            PortfolioConstraints(
                min_weight=0.20,
                max_weight=0.80,
            ),
        )

        assert minimum == pytest.approx(0.12)
        assert maximum == pytest.approx(0.18)

    def test_three_asset_range(self, three_asset_returns):
        minimum, maximum = calculate_feasible_return_range(
            three_asset_returns,
            PortfolioConstraints(max_weight=0.50),
        )

        assert minimum == pytest.approx(0.11)
        assert maximum == pytest.approx(0.17)

    def test_infeasible_bounds(self, expected_returns):
        with pytest.raises(PortfolioConstraintError):
            calculate_feasible_return_range(
                expected_returns,
                PortfolioConstraints(max_weight=0.40),
            )

    def test_fixed_weights(self, expected_returns):
        minimum, maximum = calculate_feasible_return_range(
            expected_returns,
            PortfolioConstraints(
                min_weight=0.50,
                max_weight=0.50,
            ),
        )

        assert minimum == pytest.approx(0.15)
        assert maximum == pytest.approx(0.15)


class TestMinimumVariance:
    def test_result_type(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        assert isinstance(
            result,
            PortfolioOptimizationResult,
        )

        assert result.method == "minimum_variance"
        assert result.asset_count == 2

    def test_analytical_solution(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        expected_a = 0.09 / (0.04 + 0.09)

        np.testing.assert_allclose(
            result.weights,
            [expected_a, 1.0 - expected_a],
            atol=1e-6,
        )

    def test_analytical_variance(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        expected_variance = 0.04 * 0.09 / (0.04 + 0.09)

        assert result.variance == pytest.approx(
            expected_variance,
            rel=1e-7,
        )

    def test_weights_sum_to_one(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        assert result.weights.sum() == pytest.approx(1.0)

    def test_lower_risk_than_equal_weight(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        equal_variance = 0.25 * 0.04 + 0.25 * 0.09

        assert result.variance < equal_variance

    def test_weight_cap(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
            PortfolioConstraints(max_weight=0.60),
        )

        np.testing.assert_allclose(
            result.weights,
            [0.60, 0.40],
            atol=1e-6,
        )

    def test_minimum_weight(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
            PortfolioConstraints(min_weight=0.40),
        )

        np.testing.assert_allclose(
            result.weights,
            [0.60, 0.40],
            atol=1e-6,
        )

    def test_fixed_weights(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance,
            PortfolioConstraints(
                min_weight=0.50,
                max_weight=0.50,
            ),
        )

        np.testing.assert_allclose(
            result.weights,
            [0.50, 0.50],
        )

        assert result.iterations == 0

    def test_single_asset(self):
        result = optimize_minimum_variance(
            pd.Series([0.10], index=["A"]),
            pd.DataFrame(
                [[0.04]],
                index=["A"],
                columns=["A"],
            ),
        )

        assert result.weights.iloc[0] == 1.0
        assert result.volatility == pytest.approx(0.20)

    def test_zero_covariance(self, expected_returns, covariance):
        result = optimize_minimum_variance(
            expected_returns,
            covariance * 0.0,
        )

        assert result.variance == 0.0
        assert result.sharpe_ratio is None

    def test_scale_invariance(self, expected_returns, covariance):
        original = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        scaled = optimize_minimum_variance(
            expected_returns,
            covariance * 100.0,
        )

        np.testing.assert_allclose(
            original.weights,
            scaled.weights,
            atol=1e-7,
        )

    def test_label_alignment(self, expected_returns, covariance):
        original = optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        reordered = optimize_minimum_variance(
            expected_returns,
            covariance.loc[
                ["B", "A"],
                ["B", "A"],
            ],
        )

        np.testing.assert_allclose(
            original.weights,
            reordered.weights,
            atol=1e-7,
        )

    def test_failed_solver(self, expected_returns, covariance):
        with (
            patch(
                "quantscope.portfolio.optimization.minimize",
                return_value=OptimizeResult(success=False),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            optimize_minimum_variance(
                expected_returns,
                covariance,
            )

    def test_infeasible_solver_output(self, expected_returns, covariance):
        with (
            patch(
                "quantscope.portfolio.optimization.minimize",
                return_value=OptimizeResult(
                    success=True,
                    x=np.array([0.4, 0.4]),
                    nit=1,
                ),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            optimize_minimum_variance(
                expected_returns,
                covariance,
            )


class TestMaximumSharpe:
    def test_analytical_tangency_portfolio(self, expected_returns, covariance):
        result = optimize_maximum_sharpe(
            expected_returns,
            covariance,
        )

        inverse_covariance = np.linalg.inv(covariance.to_numpy())

        analytical = inverse_covariance @ expected_returns.to_numpy()

        analytical /= analytical.sum()

        np.testing.assert_allclose(
            result.weights,
            analytical,
            atol=1e-5,
        )

    def test_nonzero_risk_free_rate(self, expected_returns, covariance):
        risk_free = 0.03

        result = optimize_maximum_sharpe(
            expected_returns,
            covariance,
            annual_risk_free_rate=risk_free,
        )

        expected = np.linalg.solve(
            covariance.to_numpy(),
            expected_returns.to_numpy() - risk_free,
        )

        expected /= expected.sum()

        np.testing.assert_allclose(
            result.weights,
            expected,
            atol=1e-5,
        )

    def test_sharpe_consistency(self, expected_returns, covariance):
        result = optimize_maximum_sharpe(
            expected_returns,
            covariance,
            annual_risk_free_rate=0.03,
        )

        expected = (result.expected_return - 0.03) / result.volatility

        assert result.sharpe_ratio == pytest.approx(expected)

    def test_better_than_equal_weight(self, expected_returns, covariance):
        result = optimize_maximum_sharpe(
            expected_returns,
            covariance,
        )

        equal_sharpe = 0.15 / np.sqrt(0.0325)

        assert result.sharpe_ratio >= equal_sharpe - 1e-8

    def test_weight_constraints(
        self,
        three_asset_returns,
        three_asset_covariance,
    ):
        result = optimize_maximum_sharpe(
            three_asset_returns,
            three_asset_covariance,
            PortfolioConstraints(
                min_weight=0.20,
                max_weight=0.40,
            ),
        )

        assert result.weights.sum() == pytest.approx(1.0)
        assert (result.weights >= 0.20 - 1e-10).all()
        assert (result.weights <= 0.40 + 1e-10).all()

    def test_no_positive_excess_return(self, expected_returns, covariance):
        with pytest.raises(PortfolioOptimizationError):
            optimize_maximum_sharpe(
                expected_returns,
                covariance,
                annual_risk_free_rate=0.25,
            )

    def test_singular_covariance_rejected(self, expected_returns):
        covariance = pd.DataFrame(
            [
                [0.04, 0.04],
                [0.04, 0.04],
            ],
            index=["A", "B"],
            columns=["A", "B"],
        )

        with pytest.raises(PortfolioOptimizationError):
            optimize_maximum_sharpe(
                expected_returns,
                covariance,
            )

    def test_negative_asset_expected_return(self, covariance):
        estimates = pd.Series(
            [-0.10, 0.20],
            index=["A", "B"],
        )

        result = optimize_maximum_sharpe(
            estimates,
            covariance,
        )

        np.testing.assert_allclose(
            result.weights,
            [0.0, 1.0],
            atol=1e-6,
        )

    def test_fixed_weights(self, expected_returns, covariance):
        result = optimize_maximum_sharpe(
            expected_returns,
            covariance,
            PortfolioConstraints(
                min_weight=0.50,
                max_weight=0.50,
            ),
        )

        np.testing.assert_allclose(
            result.weights,
            [0.50, 0.50],
        )

    def test_solver_failure(self, expected_returns, covariance):
        with (
            patch(
                "quantscope.portfolio.optimization.minimize",
                return_value=OptimizeResult(success=False),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            optimize_maximum_sharpe(
                expected_returns,
                covariance,
            )


class TestTargetReturn:
    @pytest.mark.parametrize(
        "target,expected_a",
        [
            (0.10, 1.0),
            (0.12, 0.8),
            (0.15, 0.5),
            (0.18, 0.2),
            (0.20, 0.0),
        ],
    )
    def test_analytical_weights(
        self,
        expected_returns,
        covariance,
        target,
        expected_a,
    ):
        result = optimize_target_return(
            expected_returns,
            covariance,
            target_return=target,
        )

        np.testing.assert_allclose(
            result.weights,
            [expected_a, 1.0 - expected_a],
            atol=1e-6,
        )

        assert result.expected_return == pytest.approx(
            target,
            abs=1e-8,
        )

    def test_target_metadata(self, expected_returns, covariance):
        result = optimize_target_return(
            expected_returns,
            covariance,
            target_return=0.15,
        )

        assert result.method == "target_return"
        assert result.target_return == 0.15

    @pytest.mark.parametrize(
        "target",
        [0.05, 0.25],
    )
    def test_infeasible_targets(self, expected_returns, covariance, target):
        with pytest.raises(PortfolioConstraintError):
            optimize_target_return(
                expected_returns,
                covariance,
                target_return=target,
            )

    def test_constrained_target(
        self,
        three_asset_returns,
        three_asset_covariance,
    ):
        result = optimize_target_return(
            three_asset_returns,
            three_asset_covariance,
            target_return=0.15,
            constraints=PortfolioConstraints(max_weight=0.50),
        )

        assert result.expected_return == pytest.approx(
            0.15,
            abs=1e-8,
        )

        assert result.weights.max() <= 0.50 + 1e-10

    def test_target_outside_constrained_range(
        self,
        expected_returns,
        covariance,
    ):
        with pytest.raises(PortfolioConstraintError):
            optimize_target_return(
                expected_returns,
                covariance,
                target_return=0.19,
                constraints=PortfolioConstraints(
                    min_weight=0.20,
                    max_weight=0.80,
                ),
            )

    def test_equal_expected_returns(self, covariance):
        estimates = pd.Series(
            [0.10, 0.10],
            index=["A", "B"],
        )

        result = optimize_target_return(
            estimates,
            covariance,
            target_return=0.10,
        )

        assert result.expected_return == pytest.approx(0.10)

        np.testing.assert_allclose(
            result.weights,
            [0.09 / 0.13, 0.04 / 0.13],
            atol=1e-6,
        )

    def test_invalid_target(self, expected_returns, covariance):
        with pytest.raises(PortfolioValidationError):
            optimize_target_return(
                expected_returns,
                covariance,
                target_return=np.nan,
            )

    def test_solver_failure(self, expected_returns, covariance):
        with (
            patch(
                "quantscope.portfolio.optimization.minimize",
                return_value=OptimizeResult(success=False),
            ),
            pytest.raises(PortfolioOptimizationError),
        ):
            optimize_target_return(
                expected_returns,
                covariance,
                target_return=0.15,
            )


class TestOptimizationValidation:
    @pytest.mark.parametrize(
        "optimizer",
        [
            optimize_minimum_variance,
            optimize_maximum_sharpe,
        ],
    )
    def test_infeasible_constraints(
        self,
        expected_returns,
        covariance,
        optimizer,
    ):
        with pytest.raises(PortfolioConstraintError):
            optimizer(
                expected_returns,
                covariance,
                constraints=PortfolioConstraints(max_weight=0.40),
            )

    @pytest.mark.parametrize(
        "risk_free_rate",
        [-1.0, np.nan, np.inf, True],
    )
    def test_invalid_risk_free_rate(
        self,
        expected_returns,
        covariance,
        risk_free_rate,
    ):
        with pytest.raises(PortfolioValidationError):
            optimize_minimum_variance(
                expected_returns,
                covariance,
                annual_risk_free_rate=risk_free_rate,
            )

    def test_invalid_constraint_type(
        self,
        expected_returns,
        covariance,
    ):
        with pytest.raises(PortfolioValidationError):
            optimize_minimum_variance(
                expected_returns,
                covariance,
                constraints="invalid",
            )

    def test_inputs_not_modified(
        self,
        expected_returns,
        covariance,
    ):
        original_returns = expected_returns.copy(deep=True)
        original_covariance = covariance.copy(deep=True)

        optimize_minimum_variance(
            expected_returns,
            covariance,
        )

        optimize_maximum_sharpe(
            expected_returns,
            covariance,
        )

        optimize_target_return(
            expected_returns,
            covariance,
            target_return=0.15,
        )

        pd.testing.assert_series_equal(
            expected_returns,
            original_returns,
        )

        pd.testing.assert_frame_equal(
            covariance,
            original_covariance,
        )
