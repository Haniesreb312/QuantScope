"""Tests for stochastic portfolio wealth compounding."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import (
    SimulationCalculationError,
    SimulationResourceError,
    SimulationValidationError,
)
from quantscope.simulation.portfolio import (
    calculate_portfolio_wealth_batch,
    validate_gross_return_batch,
)
from quantscope.simulation.random import create_random_generator

ASSETS = ["A", "B", "C"]

STRATEGIES = [
    "constant_weight",
    "buy_and_hold",
]


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=100,
        horizon=3,
        initial_capital=10_000.0,
        batch_size=50,
    )


@pytest.fixture
def weights():
    return pd.Series(
        [0.5, 0.3, 0.2],
        index=ASSETS,
    )


@pytest.fixture
def gross_returns():
    return np.array(
        [
            [
                [1.10, 0.95, 1.02],
                [0.90, 1.08, 1.01],
                [1.05, 1.02, 0.98],
            ],
            [
                [0.95, 0.98, 1.01],
                [1.02, 1.04, 0.97],
                [0.99, 1.03, 1.05],
            ],
        ],
        dtype=np.float64,
    )


class TestGrossReturnBatchValidation:
    def test_valid_batch(self, gross_returns, config):
        result = validate_gross_return_batch(
            gross_returns,
            ASSETS,
            config,
        )

        assert result is gross_returns

    @pytest.mark.parametrize(
        "values",
        [
            None,
            [1.0, 1.0, 1.0],
            np.ones((3, 3)),
            np.ones((1, 3, 3, 1)),
            np.ones((1, 3, 3), dtype=np.float32),
            np.ones((1, 3, 3), dtype=np.int64),
            np.ones((1, 3, 3), dtype=bool),
            np.ones((1, 3, 3), dtype=complex),
            np.ones((1, 2, 3)),
            np.ones((1, 4, 3)),
            np.ones((1, 3, 2)),
            np.ones((1, 3, 4)),
            np.ones((0, 3, 3)),
            np.zeros((1, 3, 3)),
            np.full((1, 3, 3), -1.0),
            np.full((1, 3, 3), np.nan),
            np.full((1, 3, 3), np.inf),
            np.full((1, 3, 3), -np.inf),
        ],
    )
    def test_invalid_batch(self, config, values):
        with pytest.raises(SimulationValidationError):
            validate_gross_return_batch(
                values,
                ASSETS,
                config,
            )

    def test_excessive_batch(self, config):
        with pytest.raises(SimulationResourceError):
            validate_gross_return_batch(
                np.ones((51, 3, 3)),
                ASSETS,
                config,
            )

    def test_exact_batch_limit(self, config):
        values = np.ones((50, 3, 3))

        result = validate_gross_return_batch(
            values,
            ASSETS,
            config,
        )

        assert result.shape == (50, 3, 3)

    def test_invalid_config(self, gross_returns):
        with pytest.raises(SimulationValidationError):
            validate_gross_return_batch(
                gross_returns,
                ASSETS,
                None,
            )

    def test_duplicate_assets(self, gross_returns, config):
        with pytest.raises(SimulationValidationError):
            validate_gross_return_batch(
                gross_returns,
                ["A", "A", "C"],
                config,
            )


class TestPortfolioWealth:
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_output_shape(
        self,
        gross_returns,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        wealth = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        assert wealth.shape == (2, 4)
        assert wealth.dtype == np.float64

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_initial_capital(
        self,
        gross_returns,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        wealth = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_array_equal(
            wealth[:, 0],
            [10_000.0, 10_000.0],
        )

    def test_constant_weight_reference(
        self,
        gross_returns,
        weights,
        config,
    ):
        expected = np.empty((2, 4))

        expected[:, 0] = config.initial_capital

        for path in range(2):
            for period in range(3):
                growth = sum(
                    gross_returns[path, period, asset] * weights.iloc[asset] for asset in range(3)
                )

                expected[path, period + 1] = expected[path, period] * growth

        actual = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
        )

    def test_buy_and_hold_reference(
        self,
        gross_returns,
        weights,
        config,
    ):
        config = replace(
            config,
            strategy="buy_and_hold",
        )

        expected = np.empty((2, 4))

        expected[:, 0] = config.initial_capital

        for path in range(2):
            holdings = config.initial_capital * weights.to_numpy()

            for period in range(3):
                holdings = holdings * gross_returns[path, period]

                expected[path, period + 1] = holdings.sum()

        actual = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_no_returns(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        wealth = calculate_portfolio_wealth_batch(
            np.ones((5, 3, 3)),
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_allclose(
            wealth,
            np.full((5, 4), 10_000.0),
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_identical_asset_returns(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        gross = np.full(
            (5, 3, 3),
            1.10,
        )

        wealth = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ASSETS,
            config,
        )

        expected = 10_000.0 * 1.10 ** np.arange(4)

        np.testing.assert_allclose(
            wealth,
            np.broadcast_to(expected, (5, 4)),
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_negative_returns(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        wealth = calculate_portfolio_wealth_batch(
            np.full((5, 3, 3), 0.9),
            weights,
            ASSETS,
            config,
        )

        expected = 10_000.0 * 0.9 ** np.arange(4)

        np.testing.assert_allclose(
            wealth,
            np.broadcast_to(expected, (5, 4)),
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_single_asset(self, config, strategy):
        config = replace(
            config,
            strategy=strategy,
        )

        gross = np.array([[[1.10], [0.90], [1.20]]])

        weights = pd.Series(
            [1.0],
            index=["A"],
        )

        wealth = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ["A"],
            config,
        )

        np.testing.assert_allclose(
            wealth,
            [[10_000, 11_000, 9_900, 11_880]],
        )

    def test_strategy_difference(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=2,
            initial_capital=100.0,
        )

        gross = np.array(
            [
                [
                    [2.0, 0.5],
                    [0.5, 2.0],
                ]
            ]
        )

        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "B"],
        )

        constant = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ["A", "B"],
            config,
        )

        buy_hold = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ["A", "B"],
            replace(config, strategy="buy_and_hold"),
        )

        np.testing.assert_allclose(
            constant,
            [[100.0, 125.0, 156.25]],
        )

        np.testing.assert_allclose(
            buy_hold,
            [[100.0, 125.0, 100.0]],
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_one_period_strategy_equivalence(
        self,
        weights,
        gross_returns,
        config,
        strategy,
    ):
        config = replace(
            config,
            horizon=1,
            strategy=strategy,
        )

        gross = gross_returns[:, :1, :]

        wealth = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ASSETS,
            config,
        )

        expected = config.initial_capital * (gross[:, 0, :] @ weights.to_numpy())

        np.testing.assert_allclose(
            wealth[:, 1],
            expected,
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_weight_alignment(
        self,
        gross_returns,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        original = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        reordered = calculate_portfolio_wealth_batch(
            gross_returns,
            weights.loc[["C", "A", "B"]],
            ASSETS,
            config,
        )

        np.testing.assert_array_equal(
            original,
            reordered,
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_zero_weight_assets(
        self,
        gross_returns,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        weights = pd.Series(
            [1.0, 0.0, 0.0],
            index=ASSETS,
        )

        wealth = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        expected = config.initial_capital * np.cumprod(
            gross_returns[:, :, 0],
            axis=1,
        )

        np.testing.assert_allclose(
            wealth[:, 1:],
            expected,
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_ignored_zero_weight_extreme_growth(
        self,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        gross = np.ones((1, 3, 3))
        gross[:, :, 1] = 1e200
        gross[:, :, 2] = 1e-200

        weights = pd.Series(
            [1.0, 0.0, 0.0],
            index=ASSETS,
        )

        wealth = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_allclose(
            wealth,
            np.full((1, 4), 10_000.0),
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_inputs_not_modified(
        self,
        gross_returns,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        original_returns = gross_returns.copy()
        original_weights = weights.copy()

        calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_array_equal(
            gross_returns,
            original_returns,
        )

        pd.testing.assert_series_equal(
            weights,
            original_weights,
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_readonly_returns(
        self,
        gross_returns,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        gross_returns.setflags(write=False)

        wealth = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        assert np.isfinite(wealth).all()

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_batched_consistency(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        gross = np.exp(create_random_generator(42).standard_normal((20, 3, 3)) * 0.02)

        complete = calculate_portfolio_wealth_batch(
            gross,
            weights,
            ASSETS,
            config,
        )

        first = calculate_portfolio_wealth_batch(
            gross[:10],
            weights,
            ASSETS,
            config,
        )

        second = calculate_portfolio_wealth_batch(
            gross[10:],
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_allclose(
            np.concatenate([first, second]),
            complete,
            rtol=1e-12,
        )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_custom_initial_capital(
        self,
        gross_returns,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
            initial_capital=25_000,
        )

        wealth = calculate_portfolio_wealth_batch(
            gross_returns,
            weights,
            ASSETS,
            config,
        )

        assert (wealth[:, 0] == 25_000).all()

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_weight_rounding_reconciliation(
        self,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        weights = pd.Series(
            [0.5, 0.3, 0.2 + 1e-12],
            index=ASSETS,
        )

        wealth = calculate_portfolio_wealth_batch(
            np.ones((2, 3, 3)),
            weights,
            ASSETS,
            config,
        )

        np.testing.assert_allclose(
            wealth,
            np.full((2, 4), 10_000.0),
            atol=1e-10,
            rtol=0.0,
        )


class TestPortfolioWealthValidation:
    @pytest.mark.parametrize(
        "values",
        [
            [0.1, 0.2, 0.3],
            [0.5, 0.5, 0.5],
            [-0.1, 0.5, 0.6],
            [np.inf, 0.0, 0.0],
            [np.nan, 0.5, 0.5],
        ],
    )
    def test_invalid_weights(
        self,
        gross_returns,
        config,
        values,
    ):
        weights = pd.Series(
            values,
            index=ASSETS,
        )

        with pytest.raises(SimulationValidationError):
            calculate_portfolio_wealth_batch(
                gross_returns,
                weights,
                ASSETS,
                config,
            )

    def test_missing_weight_asset(
        self,
        gross_returns,
        config,
    ):
        weights = pd.Series(
            [0.5, 0.5],
            index=["A", "B"],
        )

        with pytest.raises(SimulationValidationError):
            calculate_portfolio_wealth_batch(
                gross_returns,
                weights,
                ASSETS,
                config,
            )

    def test_invalid_weight_type(
        self,
        gross_returns,
        config,
    ):
        with pytest.raises(SimulationValidationError):
            calculate_portfolio_wealth_batch(
                gross_returns,
                [0.5, 0.3, 0.2],
                ASSETS,
                config,
            )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_wealth_overflow(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        with pytest.raises(SimulationCalculationError):
            calculate_portfolio_wealth_batch(
                np.full((1, 3, 3), 1e200),
                weights,
                ASSETS,
                config,
            )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_wealth_underflow(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        with pytest.raises(SimulationCalculationError):
            calculate_portfolio_wealth_batch(
                np.full((1, 3, 3), 1e-200),
                weights,
                ASSETS,
                config,
            )

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_very_small_positive_wealth(
        self,
        weights,
        config,
        strategy,
    ):
        config = replace(
            config,
            strategy=strategy,
        )

        wealth = calculate_portfolio_wealth_batch(
            np.full((1, 3, 3), 1e-50),
            weights,
            ASSETS,
            config,
        )

        assert np.isfinite(wealth).all()
        assert (wealth > 0.0).all()

    def test_initial_allocation_underflow(self):
        config = SimulationConfig(
            num_simulations=1,
            horizon=1,
            initial_capital=1e-300,
            strategy="buy_and_hold",
        )

        weights = pd.Series(
            [1.0, 1e-100],
            index=["A", "B"],
        )

        with pytest.raises(SimulationCalculationError):
            calculate_portfolio_wealth_batch(
                np.ones((1, 1, 2)),
                weights,
                ["A", "B"],
                config,
            )
