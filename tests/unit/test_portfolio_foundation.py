"""Tests for portfolio validation, constraints, and allocation."""

import numpy as np
import pandas as pd
import pytest

from quantscope.portfolio.allocation import (
    calculate_capital_allocation,
    create_custom_weight_portfolio,
    create_equal_weight_portfolio,
)
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.validation import (
    validate_assets,
    validate_portfolio_returns,
    validate_real_number,
    validate_weights,
)


@pytest.fixture
def weights():
    return pd.Series(
        [0.4, 0.35, 0.25],
        index=["AAPL", "MSFT", "SPY"],
    )


class TestAssetValidation:
    @pytest.mark.parametrize(
        "assets",
        [
            ["AAPL"],
            ["AAPL", "MSFT"],
            ("SPY", "GLD", "TLT"),
        ],
    )
    def test_valid_assets(self, assets):
        assert validate_assets(assets) == list(assets)

    @pytest.mark.parametrize(
        "assets",
        [
            [],
            (),
            None,
            "AAPL",
            123,
            ["AAPL", "AAPL"],
            ["AAPL", ""],
            ["AAPL", " "],
            [" AAPL"],
            ["AAPL "],
            ["AAPL", None],
            ["AAPL", 123],
        ],
    )
    def test_invalid_assets(self, assets):
        with pytest.raises(PortfolioValidationError):
            validate_assets(assets)


class TestNumberValidation:
    @pytest.mark.parametrize(
        "value",
        [0, 1, -1, 0.25, np.int64(5), np.float64(0.5)],
    )
    def test_valid_number(self, value):
        assert validate_real_number(value, "Value") == float(value)

    @pytest.mark.parametrize(
        "value",
        [
            True,
            False,
            np.bool_(True),
            None,
            "0.5",
            1 + 2j,
            np.nan,
            np.inf,
            -np.inf,
            10**400,
        ],
    )
    def test_invalid_number(self, value):
        with pytest.raises(PortfolioValidationError):
            validate_real_number(value, "Value")


class TestWeightValidation:
    def test_valid_weights(self, weights):
        result = validate_weights(weights)

        assert result.sum() == pytest.approx(1.0)
        assert result.name == "weight"
        assert result.index.name == "symbol"

    def test_asset_alignment(self, weights):
        result = validate_weights(
            weights,
            ["SPY", "MSFT", "AAPL"],
        )

        assert result.index.tolist() == [
            "SPY",
            "MSFT",
            "AAPL",
        ]

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.25, 0.35, 0.4],
        )

    def test_input_not_modified(self, weights):
        original = weights.copy(deep=True)

        validate_weights(weights)

        pd.testing.assert_series_equal(weights, original)

    def test_independent_result(self, weights):
        result = validate_weights(weights)

        result.iloc[0] = 0.99

        assert weights.iloc[0] == pytest.approx(0.4)

    def test_single_asset(self):
        result = validate_weights(pd.Series([1.0], index=["AAPL"]))

        assert result.iloc[0] == 1.0

    def test_zero_weight_allowed(self):
        result = validate_weights(pd.Series([1.0, 0.0], index=["A", "B"]))

        assert result.loc["B"] == 0.0

    def test_invalid_type(self):
        with pytest.raises(PortfolioValidationError):
            validate_weights([0.5, 0.5])

    def test_empty_weights(self):
        with pytest.raises(PortfolioValidationError):
            validate_weights(pd.Series(dtype="float64"))

    def test_duplicate_labels(self):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "A"],
        )

        with pytest.raises(PortfolioValidationError):
            validate_weights(weights)

    def test_missing_label(self):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", None],
        )

        with pytest.raises(PortfolioValidationError):
            validate_weights(weights)

    def test_multiindex_rejected(self):
        weights = pd.Series(
            [0.5, 0.5],
            index=pd.MultiIndex.from_tuples([("A", 1), ("B", 2)]),
        )

        with pytest.raises(PortfolioValidationError):
            validate_weights(weights)

    @pytest.mark.parametrize(
        "values",
        [
            ["0.5", "0.5"],
            [True, False],
            [0.5 + 1j, 0.5 - 1j],
            [np.nan, 0.5],
            [np.inf, 0.5],
            [-np.inf, 0.5],
        ],
    )
    def test_invalid_numeric_weights(self, values):
        weights = pd.Series(
            values,
            index=["A", "B"],
        )

        with pytest.raises(PortfolioValidationError):
            validate_weights(weights)

    @pytest.mark.parametrize(
        "values",
        [
            [-0.1, 1.1],
            [1.1, 0.0],
            [0.4, 0.4],
            [0.6, 0.6],
            [0.0, 0.0],
        ],
    )
    def test_invalid_allocations(self, values):
        weights = pd.Series(
            values,
            index=["A", "B"],
        )

        with pytest.raises(PortfolioConstraintError):
            validate_weights(weights)

    def test_missing_requested_asset(self, weights):
        with pytest.raises(PortfolioValidationError):
            validate_weights(
                weights,
                ["AAPL", "MSFT", "GLD"],
            )

    def test_sum_tolerance(self):
        weights = pd.Series(
            [0.5, 0.5 - 1e-12],
            index=["A", "B"],
        )

        validate_weights(weights)


class TestPortfolioReturnValidation:
    def test_valid_matrix(self):
        returns = pd.DataFrame(
            {
                "A": [0.01, -0.02, 0.03],
                "B": [0.02, 0.01, -0.01],
            }
        )

        result = validate_portfolio_returns(returns)

        pd.testing.assert_frame_equal(result, returns)

    def test_series_rejected(self):
        with pytest.raises(PortfolioValidationError):
            validate_portfolio_returns(pd.Series([0.01, 0.02]))

    @pytest.mark.parametrize(
        "returns",
        [
            pd.DataFrame({"A": [0.01]}),
            pd.DataFrame({"A": [0.01, np.nan]}),
            pd.DataFrame({"A": [0.01, np.inf]}),
            pd.DataFrame({"A": [0.01, -1.0]}),
            pd.DataFrame({"A": ["0.01", "0.02"]}),
            pd.DataFrame(),
        ],
    )
    def test_invalid_matrix(self, returns):
        with pytest.raises(PortfolioValidationError):
            validate_portfolio_returns(returns)

    def test_multiindex_rejected(self):
        returns = pd.DataFrame(
            {"A": [0.01, 0.02]},
            index=pd.MultiIndex.from_tuples([(2024, 1), (2024, 2)]),
        )

        with pytest.raises(PortfolioValidationError):
            validate_portfolio_returns(returns)


class TestPortfolioConstraints:
    def test_default_constraints(self):
        constraints = PortfolioConstraints()

        assert constraints.min_weight == 0.0
        assert constraints.max_weight == 1.0

    def test_custom_constraints(self):
        constraints = PortfolioConstraints(
            min_weight=0.1,
            max_weight=0.5,
        )

        constraints.validate_feasibility(3)

    @pytest.mark.parametrize(
        "minimum,maximum",
        [
            (-0.1, 0.5),
            (0.0, 1.1),
            (0.6, 0.4),
            (0.0, -0.1),
            (1.1, 1.0),
        ],
    )
    def test_invalid_boundaries(self, minimum, maximum):
        with pytest.raises(PortfolioConstraintError):
            PortfolioConstraints(
                min_weight=minimum,
                max_weight=maximum,
            )

    @pytest.mark.parametrize(
        "minimum,maximum",
        [
            (np.nan, 1.0),
            (0.0, np.inf),
            (True, 1.0),
            ("0.1", 0.5),
        ],
    )
    def test_invalid_boundary_types(self, minimum, maximum):
        with pytest.raises(PortfolioValidationError):
            PortfolioConstraints(
                min_weight=minimum,
                max_weight=maximum,
            )

    def test_infeasible_minimum(self):
        constraints = PortfolioConstraints(
            min_weight=0.4,
            max_weight=1.0,
        )

        with pytest.raises(PortfolioConstraintError):
            constraints.validate_feasibility(3)

    def test_infeasible_maximum(self):
        constraints = PortfolioConstraints(max_weight=0.2)

        with pytest.raises(PortfolioConstraintError):
            constraints.validate_feasibility(3)

    @pytest.mark.parametrize(
        "asset_count",
        [0, -1, True, 2.5, "3", None],
    )
    def test_invalid_asset_count(self, asset_count):
        with pytest.raises(PortfolioValidationError):
            PortfolioConstraints().validate_feasibility(asset_count)

    def test_optimizer_bounds(self):
        constraints = PortfolioConstraints(
            min_weight=0.1,
            max_weight=0.6,
        )

        assert constraints.bounds(3) == (
            (0.1, 0.6),
            (0.1, 0.6),
            (0.1, 0.6),
        )

    def test_valid_constrained_weights(self, weights):
        constraints = PortfolioConstraints(
            min_weight=0.2,
            max_weight=0.5,
        )

        result = constraints.validate(weights)

        assert result.sum() == pytest.approx(1.0)

    def test_minimum_violation(self, weights):
        constraints = PortfolioConstraints(
            min_weight=0.3,
            max_weight=0.6,
        )

        with pytest.raises(PortfolioConstraintError):
            constraints.validate(weights)

    def test_maximum_violation(self, weights):
        constraints = PortfolioConstraints(max_weight=0.35)

        with pytest.raises(PortfolioConstraintError):
            constraints.validate(weights)


class TestEqualWeightAllocation:
    @pytest.mark.parametrize(
        "asset_count",
        [1, 2, 3, 5, 10, 15, 100],
    )
    def test_equal_weights(self, asset_count):
        assets = [f"ASSET_{i}" for i in range(asset_count)]

        result = create_equal_weight_portfolio(assets)

        assert len(result) == asset_count
        assert result.sum() == pytest.approx(1.0)

        np.testing.assert_allclose(
            result.to_numpy(),
            np.full(asset_count, 1.0 / asset_count),
        )

    def test_custom_constraints(self):
        result = create_equal_weight_portfolio(
            ["A", "B", "C", "D"],
            PortfolioConstraints(
                min_weight=0.1,
                max_weight=0.3,
            ),
        )

        assert (result == 0.25).all()

    def test_infeasible_constraints(self):
        with pytest.raises(PortfolioConstraintError):
            create_equal_weight_portfolio(
                ["A", "B"],
                PortfolioConstraints(max_weight=0.4),
            )

    def test_asset_order_preserved(self):
        assets = ["SPY", "AAPL", "MSFT"]

        result = create_equal_weight_portfolio(assets)

        assert result.index.tolist() == assets


class TestCustomWeightAllocation:
    def test_mapping_input(self):
        result = create_custom_weight_portfolio({"A": 0.6, "B": 0.4})

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.6, 0.4],
        )

    def test_series_input(self, weights):
        result = create_custom_weight_portfolio(weights)

        np.testing.assert_allclose(result, weights)

    def test_requested_asset_order(self):
        result = create_custom_weight_portfolio(
            {"A": 0.7, "B": 0.3},
            assets=["B", "A"],
        )

        assert result.index.tolist() == ["B", "A"]

        np.testing.assert_allclose(
            result.to_numpy(),
            [0.3, 0.7],
        )

    def test_custom_constraints(self):
        result = create_custom_weight_portfolio(
            {"A": 0.6, "B": 0.4},
            constraints=PortfolioConstraints(
                min_weight=0.2,
                max_weight=0.7,
            ),
        )

        assert result.sum() == pytest.approx(1.0)

    def test_constraint_violation(self):
        with pytest.raises(PortfolioConstraintError):
            create_custom_weight_portfolio(
                {"A": 0.8, "B": 0.2},
                constraints=PortfolioConstraints(max_weight=0.6),
            )

    def test_invalid_mapping_value(self):
        with pytest.raises(PortfolioValidationError):
            create_custom_weight_portfolio({"A": "0.6", "B": 0.4})

    def test_invalid_input_type(self):
        with pytest.raises(PortfolioValidationError):
            create_custom_weight_portfolio([0.6, 0.4])

    def test_no_silent_normalization(self):
        with pytest.raises(PortfolioConstraintError):
            create_custom_weight_portfolio({"A": 0.3, "B": 0.3})


class TestCapitalAllocation:
    def test_known_capital_allocation(self, weights):
        result = calculate_capital_allocation(
            weights,
            100000.0,
        )

        np.testing.assert_allclose(
            result.to_numpy(),
            [40000.0, 35000.0, 25000.0],
        )

    def test_total_capital_preserved(self, weights):
        result = calculate_capital_allocation(
            weights,
            25000.0,
        )

        assert result.sum() == pytest.approx(25000.0)

    def test_output_name(self, weights):
        result = calculate_capital_allocation(
            weights,
            10000.0,
        )

        assert result.name == "capital_allocation"

    @pytest.mark.parametrize(
        "capital",
        [0.0, -1000.0],
    )
    def test_nonpositive_capital(self, weights, capital):
        with pytest.raises(PortfolioConstraintError):
            calculate_capital_allocation(
                weights,
                capital,
            )

    @pytest.mark.parametrize(
        "capital",
        [np.nan, np.inf, True, None, "10000"],
    )
    def test_invalid_capital(self, weights, capital):
        with pytest.raises(PortfolioValidationError):
            calculate_capital_allocation(
                weights,
                capital,
            )
