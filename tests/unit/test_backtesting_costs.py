"""Mathematical tests for self-financing portfolio transaction costs."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.costs import (
    TransactionResult,
    execute_rebalance,
)
from quantscope.backtesting.exceptions import (
    BacktestConfigurationError,
    BacktestExecutionError,
    BacktestValidationError,
)


@pytest.fixture
def config():
    return BacktestConfig(
        transaction_cost_bps=10.0,
    )


@pytest.fixture
def holdings():
    return pd.Series(
        [60_000.0, 25_000.0, 15_000.0],
        index=["AAPL", "MSFT", "SPY"],
    )


@pytest.fixture
def target():
    return pd.Series(
        [0.30, 0.40, 0.30],
        index=["AAPL", "MSFT", "SPY"],
    )


class TestInitialAllocation:
    @pytest.mark.parametrize(
        "bps",
        [0.0, 1.0, 10.0, 50.0, 100.0, 1000.0, 9999.0],
    )
    def test_exact_initial_allocation(self, target, config, bps):
        current = replace(
            config,
            transaction_cost_bps=bps,
        )

        capital = 100_000.0

        result = execute_rebalance(
            target * 0.0,
            target,
            current,
            initial_cash=capital,
        )

        rate = bps / 10_000.0
        expected = capital / (1.0 + rate)

        assert result.is_initial
        assert result.wealth_before == capital

        assert result.wealth_after == pytest.approx(expected)

        assert result.transaction_cost == pytest.approx(expected * rate)

        assert result.purchases == pytest.approx(expected)
        assert result.sales == 0.0

        np.testing.assert_allclose(
            result.weights,
            target,
            atol=1e-12,
        )

        assert result.target_one_way_turnover == 1.0

    def test_initial_cost_disabled(self, target, config):
        result = execute_rebalance(
            target * 0.0,
            target,
            replace(config, charge_initial_allocation=False),
            initial_cash=100_000.0,
        )

        assert result.transaction_cost == 0.0
        assert result.wealth_after == pytest.approx(100_000.0)
        assert result.applied_cost_rate == 0.0

    def test_initial_cash_balance(self, target, config):
        result = execute_rebalance(
            target * 0.0,
            target,
            config,
            initial_cash=100_000.0,
        )

        assert (result.purchases + result.transaction_cost) == pytest.approx(100_000.0)

    def test_single_asset_initial_allocation(self, config):
        result = execute_rebalance(
            pd.Series([0.0], index=["A"]),
            pd.Series([1.0], index=["A"]),
            config,
            initial_cash=1000.0,
        )

        assert result.wealth_after == pytest.approx(1000.0 / 1.001)

        assert result.weights.iloc[0] == pytest.approx(1.0)


class TestRebalancing:
    def test_result_type(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        assert isinstance(result, TransactionResult)
        assert not result.is_initial

    def test_zero_cost_rebalancing(self, holdings, target, config):
        result = execute_rebalance(
            holdings,
            target,
            replace(config, transaction_cost_bps=0.0),
        )

        assert result.wealth_after == pytest.approx(100_000.0)
        assert result.transaction_cost == 0.0

        np.testing.assert_allclose(
            result.holdings,
            [30_000.0, 40_000.0, 30_000.0],
        )

        np.testing.assert_allclose(
            result.trades,
            [-30_000.0, 15_000.0, 15_000.0],
        )

        assert result.purchases == pytest.approx(30_000.0)
        assert result.sales == pytest.approx(30_000.0)

        assert result.gross_turnover == pytest.approx(0.60)
        assert result.target_one_way_turnover == pytest.approx(0.30)

    def test_exact_positive_cost_solution(
        self,
        holdings,
        target,
        config,
    ):
        result = execute_rebalance(holdings, target, config)

        rate = config.transaction_cost_rate

        # AAPL is sold while MSFT and SPY are purchased.
        # Gross traded notional = 0.4 * post_wealth + 20,000.
        expected = (100_000.0 - rate * 20_000.0) / (1.0 + 0.4 * rate)

        assert result.wealth_after == pytest.approx(
            expected,
            abs=1e-8,
        )

        assert result.transaction_cost == pytest.approx(rate * (0.4 * expected + 20_000.0))

    def test_target_weights_preserved(
        self,
        holdings,
        target,
        config,
    ):
        result = execute_rebalance(holdings, target, config)

        np.testing.assert_allclose(
            result.weights,
            target,
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "bps",
        [0.0, 1.0, 10.0, 100.0, 1000.0, 9999.0],
    )
    def test_wealth_conservation(
        self,
        holdings,
        target,
        config,
        bps,
    ):
        result = execute_rebalance(
            holdings,
            target,
            replace(config, transaction_cost_bps=bps),
        )

        assert (result.wealth_after + result.transaction_cost) == pytest.approx(
            result.wealth_before
        )

    def test_cash_conservation(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        assert result.sales == pytest.approx(result.purchases + result.transaction_cost)

        assert result.net_cash_spent == pytest.approx(-result.transaction_cost)

    def test_cost_based_on_actual_trades(
        self,
        holdings,
        target,
        config,
    ):
        result = execute_rebalance(holdings, target, config)

        expected = result.trades.abs().sum() * config.transaction_cost_rate

        assert result.transaction_cost == pytest.approx(expected)

    def test_no_trade_no_cost(self, holdings, config):
        target = holdings / holdings.sum()

        result = execute_rebalance(
            holdings,
            target,
            config,
        )

        assert result.traded_notional == pytest.approx(
            0.0,
            abs=1e-9,
        )

        assert result.transaction_cost == pytest.approx(
            0.0,
            abs=1e-9,
        )

    def test_higher_cost_reduces_wealth(
        self,
        holdings,
        target,
        config,
    ):
        results = [
            execute_rebalance(
                holdings,
                target,
                replace(
                    config,
                    transaction_cost_bps=bps,
                ),
            )
            for bps in [0.0, 10.0, 50.0, 100.0]
        ]

        wealth = [result.wealth_after for result in results]

        assert wealth == sorted(wealth, reverse=True)

    def test_complete_portfolio_switch(self, config):
        current = pd.Series(
            [100_000.0, 0.0],
            index=["A", "B"],
        )

        target = pd.Series(
            [0.0, 1.0],
            index=["A", "B"],
        )

        result = execute_rebalance(
            current,
            target,
            config,
        )

        rate = config.transaction_cost_rate

        expected = 100_000.0 * (1.0 - rate) / (1.0 + rate)

        assert result.wealth_after == pytest.approx(expected)
        assert result.sales == pytest.approx(100_000.0)
        assert result.purchases == pytest.approx(expected)
        assert result.target_one_way_turnover == pytest.approx(1.0)

    def test_initial_cost_setting_does_not_disable_rebalance_fees(
        self,
        holdings,
        target,
        config,
    ):
        result = execute_rebalance(
            holdings,
            target,
            replace(config, charge_initial_allocation=False),
        )

        assert result.transaction_cost > 0.0


class TestTransactionDiagnostics:
    def test_gross_turnover(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        assert result.gross_turnover == pytest.approx(result.traded_notional / result.wealth_before)

    def test_target_turnover(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        assert result.target_one_way_turnover == pytest.approx(0.30)

    def test_cost_fraction(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        assert result.transaction_cost_fraction == pytest.approx(
            result.transaction_cost / result.wealth_before
        )

    def test_trade_notional(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        assert result.traded_notional == pytest.approx(result.purchases + result.sales)

    def test_asset_alignment(self, holdings, target, config):
        first = execute_rebalance(
            holdings,
            target,
            config,
        )

        second = execute_rebalance(
            holdings,
            target.iloc[::-1],
            config,
        )

        assert first == second

    def test_input_not_modified(self, holdings, target, config):
        original_holdings = holdings.copy(deep=True)
        original_target = target.copy(deep=True)

        execute_rebalance(
            holdings,
            target,
            config,
        )

        pd.testing.assert_series_equal(
            holdings,
            original_holdings,
        )

        pd.testing.assert_series_equal(
            target,
            original_target,
        )

    def test_immutable_result(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        with pytest.raises(FrozenInstanceError):
            result.wealth_after = 0.0

    def test_independent_holdings(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        extracted = result.holdings
        extracted.iloc[0] = 999.0

        assert result.holdings.iloc[0] != 999.0

    def test_independent_trades(self, holdings, target, config):
        result = execute_rebalance(holdings, target, config)

        extracted = result.trades
        extracted.iloc[0] = 999.0

        assert result.trades.iloc[0] != 999.0


class TestNumericalProperties:
    @pytest.mark.parametrize(
        "scale",
        [1e-100, 0.01, 1.0, 100.0, 1e100],
    )
    def test_scale_invariance(
        self,
        holdings,
        target,
        config,
        scale,
    ):
        baseline = execute_rebalance(
            holdings,
            target,
            config,
        )

        scaled = execute_rebalance(
            holdings * scale,
            target,
            config,
        )

        assert scaled.wealth_after / scale == pytest.approx(baseline.wealth_after)

        assert scaled.transaction_cost / scale == pytest.approx(baseline.transaction_cost)

        assert scaled.gross_turnover == pytest.approx(baseline.gross_turnover)

    @pytest.mark.parametrize("seed", range(20))
    def test_randomized_self_financing_accounting(
        self,
        config,
        seed,
    ):
        generator = np.random.default_rng(seed)

        assets = [f"A{i}" for i in range(10)]

        current = pd.Series(
            generator.dirichlet(np.ones(10)) * 100_000.0,
            index=assets,
        )

        target = pd.Series(
            generator.dirichlet(np.ones(10)),
            index=assets,
        )

        result = execute_rebalance(
            current,
            target,
            config,
        )

        assert result.wealth_after > 0.0
        assert result.transaction_cost >= 0.0

        assert (result.wealth_after + result.transaction_cost) == pytest.approx(
            result.wealth_before,
            rel=1e-12,
        )

        assert result.sales == pytest.approx(
            result.purchases + result.transaction_cost,
            abs=1e-8,
        )

        np.testing.assert_allclose(
            result.weights,
            target,
            atol=1e-12,
        )

        assert result.holdings.sum() == pytest.approx(result.wealth_after)


class TestInvalidTransactions:
    @pytest.mark.parametrize(
        "value",
        [None, [], {}, np.array([1.0, 2.0, 3.0])],
    )
    def test_invalid_holdings_container(
        self,
        target,
        config,
        value,
    ):
        with pytest.raises(BacktestValidationError):
            execute_rebalance(value, target, config)

    @pytest.mark.parametrize(
        "value",
        [-1.0, np.nan, np.inf, -np.inf],
    )
    def test_invalid_holding_values(
        self,
        holdings,
        target,
        config,
        value,
    ):
        holdings.iloc[0] = value

        with pytest.raises(BacktestValidationError):
            execute_rebalance(holdings, target, config)

    @pytest.mark.parametrize(
        "dtype",
        ["str", "bool", "complex128"],
    )
    def test_invalid_holding_dtypes(
        self,
        holdings,
        target,
        config,
        dtype,
    ):
        with pytest.raises(BacktestValidationError):
            execute_rebalance(
                holdings.astype(dtype),
                target,
                config,
            )

    @pytest.mark.parametrize(
        "cash",
        [-1.0, True, None, "1000", np.nan, np.inf, 10**400],
    )
    def test_invalid_initial_cash(
        self,
        target,
        config,
        cash,
    ):
        with pytest.raises(BacktestValidationError):
            execute_rebalance(
                target * 0.0,
                target,
                config,
                initial_cash=cash,
            )

    def test_cash_and_existing_holdings(
        self,
        holdings,
        target,
        config,
    ):
        with pytest.raises(BacktestValidationError):
            execute_rebalance(
                holdings,
                target,
                config,
                initial_cash=1000.0,
            )

    def test_zero_portfolio_wealth(self, target, config):
        with pytest.raises(BacktestExecutionError):
            execute_rebalance(
                target * 0.0,
                target,
                config,
            )

    def test_invalid_target_weights(
        self,
        holdings,
        target,
        config,
    ):
        with pytest.raises(BacktestValidationError):
            execute_rebalance(
                holdings,
                target * 0.5,
                config,
            )

    def test_unknown_target_asset(
        self,
        holdings,
        target,
        config,
    ):
        target.index = ["AAPL", "MSFT", "UNKNOWN"]

        with pytest.raises(BacktestValidationError):
            execute_rebalance(holdings, target, config)

    def test_invalid_config(self, holdings, target):
        with pytest.raises(BacktestConfigurationError):
            execute_rebalance(holdings, target, None)

    def test_wealth_overflow(self, target, config):
        holdings = pd.Series(
            [1e308, 1e308, 1e308],
            index=target.index,
        )

        with pytest.raises(BacktestExecutionError):
            execute_rebalance(holdings, target, config)
