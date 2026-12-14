"""Tests for historical backtesting performance and risk analytics."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.backtesting.allocation import build_allocation_plan
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import execute_historical_portfolio
from quantscope.backtesting.performance import (
    BacktestPerformance,
    _calculate_historical_tail_risk,
    _calculate_longest_underwater,
    _optional_ratio,
    analyze_backtest_performance,
)


@pytest.fixture
def config():
    return BacktestConfig(
        initial_capital=100_000.0,
        lookback=2,
        min_training_observations=2,
        execution_delay=1,
        rebalance_frequency="never",
        transaction_cost_bps=0.0,
        periods_per_year=252,
    )


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "A": [
                90.0,
                95.0,
                98.0,
                100.0,
                110.0,
                88.0,
                99.0,
                110.0,
                121.0,
            ]
        },
        index=pd.bdate_range(
            "2024-01-02",
            periods=9,
        ),
    )


def run_execution(prices, config):
    plan = build_allocation_plan(prices, config)

    return execute_historical_portfolio(
        prices,
        plan,
        config,
    )


@pytest.fixture
def execution(prices, config):
    return run_execution(prices, config)


@pytest.fixture
def performance(execution):
    return analyze_backtest_performance(execution)


class TestPerformanceStructure:
    def test_result_type(self, performance):
        assert isinstance(performance, BacktestPerformance)

    def test_frozen_result(self, performance):
        with pytest.raises(FrozenInstanceError):
            performance.final_wealth = 0.0

    def test_initial_capital(self, performance):
        assert performance.initial_capital == 100_000.0

    def test_initial_investment(self, performance):
        assert performance.initial_invested_wealth == pytest.approx(100_000.0)

    def test_final_wealth(self, performance):
        assert performance.final_wealth == pytest.approx(121_000.0)

    def test_net_profit(self, performance):
        assert performance.net_profit == pytest.approx(21_000.0)

    def test_observation_count(self, performance):
        assert performance.observation_count == 5

    def test_annualization_frequency(self, performance):
        assert performance.periods_per_year == 252

    def test_evaluation_years(self, performance):
        assert performance.evaluation_years == pytest.approx(5 / 252)

    def test_evaluation_dates(self, performance, execution):
        assert performance.evaluation_start == execution.evaluation_start
        assert performance.evaluation_end == execution.evaluation_end

    def test_frame_columns(self, performance):
        assert performance.to_frame().columns.tolist() == [
            "cumulative_return",
            "drawdown",
            "running_peak",
        ]

    def test_frame_index(self, performance, execution):
        assert performance.to_frame().index.equals(execution.wealth.index)


class TestReturnMetrics:
    def test_total_return(self, performance):
        assert performance.total_return == pytest.approx(0.21)

    def test_annualized_return(self, performance):
        expected = 1.21 ** (252 / 5) - 1.0

        assert performance.annualized_return == pytest.approx(expected)

    def test_annualized_arithmetic_return(
        self,
        execution,
        performance,
    ):
        expected = execution.net_returns.mean() * 252

        assert performance.annualized_arithmetic_return == (pytest.approx(expected))

    def test_mean_period_return(self, execution, performance):
        assert performance.mean_period_return == pytest.approx(execution.net_returns.mean())

    def test_exact_cumulative_returns(self, performance):
        np.testing.assert_allclose(
            performance.cumulative_returns,
            [0.0, 0.10, -0.12, -0.01, 0.10, 0.21],
            atol=1e-12,
        )

    def test_annualized_percentage_property(self, performance):
        assert performance.annualized_return_pct == pytest.approx(
            performance.annualized_return * 100.0
        )

    @pytest.mark.parametrize("frequency", [12, 52, 252, 365])
    def test_custom_annualization(self, prices, config, frequency):
        current = replace(
            config,
            periods_per_year=frequency,
        )

        result = analyze_backtest_performance(run_execution(prices, current))

        assert result.annualized_return == pytest.approx(1.21 ** (frequency / 5) - 1.0)


class TestRiskAdjustedMetrics:
    def test_annualized_volatility(self, execution, performance):
        expected = execution.net_returns.std(ddof=1) * np.sqrt(252)

        assert performance.annualized_volatility == pytest.approx(expected)

    def test_sharpe_ratio(self, execution, performance):
        expected = execution.net_returns.mean() / execution.net_returns.std(ddof=1) * np.sqrt(252)

        assert performance.sharpe_ratio == pytest.approx(expected)

    def test_downside_deviation(self, execution, performance):
        expected = np.sqrt(
            np.mean(
                np.minimum(
                    execution.net_returns.to_numpy(),
                    0.0,
                )
                ** 2
            )
            * 252
        )

        assert performance.annualized_downside_deviation == (pytest.approx(expected))

    def test_sortino_ratio(self, performance):
        expected = performance.mean_period_return * 252 / performance.annualized_downside_deviation

        assert performance.sortino_ratio == pytest.approx(expected)

    def test_calmar_ratio(self, performance):
        expected = performance.annualized_return / abs(performance.maximum_drawdown)

        assert performance.calmar_ratio == pytest.approx(expected)

    @pytest.mark.parametrize("annual_rate", [-0.05, 0.0, 0.02, 0.10])
    def test_risk_free_rate_conversion(
        self,
        prices,
        config,
        annual_rate,
    ):
        current = replace(
            config,
            annual_risk_free_rate=annual_rate,
        )

        execution = run_execution(prices, current)
        result = analyze_backtest_performance(execution)

        periodic_rate = (1.0 + annual_rate) ** (1.0 / 252) - 1.0

        expected = (
            (execution.net_returns.mean() - periodic_rate)
            * np.sqrt(252)
            / execution.net_returns.std(ddof=1)
        )

        assert result.sharpe_ratio == pytest.approx(expected)


class TestDrawdownMetrics:
    def test_exact_drawdown_path(self, performance):
        np.testing.assert_allclose(
            performance.drawdowns,
            [0.0, 0.0, -0.20, -0.10, 0.0, 0.0],
            atol=1e-12,
        )

    def test_running_peaks(self, performance):
        np.testing.assert_allclose(
            performance.running_peaks,
            [
                100_000.0,
                110_000.0,
                110_000.0,
                110_000.0,
                110_000.0,
                121_000.0,
            ],
        )

    def test_maximum_drawdown(self, performance):
        assert performance.maximum_drawdown == pytest.approx(-0.20)

    def test_maximum_drawdown_percentage(self, performance):
        assert performance.maximum_drawdown_pct == pytest.approx(-20.0)

    def test_mean_drawdown(self, performance):
        assert performance.mean_drawdown == pytest.approx(-0.05)

    def test_current_drawdown(self, performance):
        assert performance.current_drawdown == pytest.approx(0.0)

    def test_peak_date(self, performance, prices):
        assert performance.drawdown_peak_date == prices.index[4]

    def test_trough_date(self, performance, prices):
        assert performance.drawdown_trough_date == prices.index[5]

    def test_recovery_date(self, performance, prices):
        assert performance.drawdown_recovery_date == prices.index[7]

    def test_recovered_property(self, performance):
        assert performance.recovered

    def test_peak_to_trough_duration(self, performance):
        assert performance.drawdown_peak_to_trough_observations == 1

    def test_longest_underwater_duration(self, performance):
        assert performance.longest_underwater_observations == 2

    def test_unrecovered_drawdown(self, prices, config):
        execution = run_execution(
            prices.iloc[:7],
            config,
        )

        result = analyze_backtest_performance(execution)

        assert result.drawdown_recovery_date is None
        assert not result.recovered

    def test_drawdown_bounds(self, performance):
        assert (performance.drawdowns <= 0.0).all()
        assert (performance.drawdowns >= -1.0).all()

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([0.0, 0.0], 0),
            ([-0.1, -0.2], 2),
            ([0.0, -0.1, 0.0, -0.2, -0.3], 2),
            ([-0.1, -0.2, -0.3, 0.0, -0.1], 3),
        ],
    )
    def test_underwater_duration(self, values, expected):
        assert _calculate_longest_underwater(np.array(values)) == expected


class TestHistoricalTailRisk:
    def test_historical_var(self, performance):
        assert performance.historical_value_at_risk == pytest.approx(0.20)

    def test_historical_expected_shortfall(self, performance):
        assert performance.historical_expected_shortfall == (pytest.approx(0.20))

    def test_effective_tail_observations(self, performance):
        assert performance.effective_tail_observations == (pytest.approx(0.25))

    def test_exact_fractional_tail(self):
        returns = np.array(
            [-0.20, -0.10, 0.0, 0.10],
            dtype=np.float64,
        )

        var, es, tail = _calculate_historical_tail_risk(
            returns,
            0.625,
        )

        assert tail == pytest.approx(1.5)
        assert var == pytest.approx(0.10)
        assert es == pytest.approx((0.20 + 0.5 * 0.10) / 1.5)

    def test_complete_tail_observations(self):
        returns = np.array(
            [-0.20, -0.10, 0.0, 0.10],
            dtype=np.float64,
        )

        var, es, tail = _calculate_historical_tail_risk(
            returns,
            0.50,
        )

        assert tail == pytest.approx(2.0)
        assert var == pytest.approx(0.0)
        assert es == pytest.approx(0.15)

    def test_all_positive_returns(self):
        returns = np.array(
            [0.01, 0.02, 0.03],
            dtype=np.float64,
        )

        var, es, _ = _calculate_historical_tail_risk(
            returns,
            0.95,
        )

        assert var == pytest.approx(-0.01)
        assert es == pytest.approx(-0.01)

    @pytest.mark.parametrize(
        "confidence",
        [0.50, 0.80, 0.90, 0.95, 0.99],
    )
    def test_expected_shortfall_not_below_var(
        self,
        execution,
        confidence,
    ):
        var, es, _ = _calculate_historical_tail_risk(
            execution.net_returns.to_numpy(),
            confidence,
        )

        assert es >= var - 1e-12


class TestReturnDistribution:
    def test_profitable_periods(self, performance):
        assert performance.profitable_periods == 4

    def test_losing_periods(self, performance):
        assert performance.losing_periods == 1

    def test_flat_periods(self, performance):
        assert performance.flat_periods == 0

    def test_win_rate(self, performance):
        assert performance.win_rate == pytest.approx(0.8)

    def test_loss_rate(self, performance):
        assert performance.loss_rate == pytest.approx(0.2)

    def test_flat_rate(self, performance):
        assert performance.flat_rate == 0.0

    def test_rate_partition(self, performance):
        assert (
            performance.win_rate + performance.loss_rate + performance.flat_rate
        ) == pytest.approx(1.0)

    def test_best_period(self, performance):
        assert performance.best_period_return == pytest.approx(0.125)

    def test_worst_period(self, performance):
        assert performance.worst_period_return == pytest.approx(-0.20)

    def test_profit_factor(self, execution, performance):
        returns = execution.net_returns

        expected = returns[returns > 0.0].sum() / abs(returns[returns < 0.0].sum())

        assert performance.profit_factor == pytest.approx(expected)


class TestTransactionDiagnostics:
    def test_initial_cost_in_total_return(self, prices, config):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = analyze_backtest_performance(run_execution(prices, current))

        assert result.total_return == pytest.approx(1.21 / 1.001 - 1.0)

    def test_initial_cost_in_drawdown(self, prices, config):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = analyze_backtest_performance(run_execution(prices, current))

        assert result.drawdowns.iloc[0] == pytest.approx(1.0 / 1.001 - 1.0)

    def test_initial_cost_in_annualized_return(
        self,
        prices,
        config,
    ):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = analyze_backtest_performance(run_execution(prices, current))

        expected = (1.21 / 1.001) ** (252 / 5) - 1.0

        assert result.annualized_return == pytest.approx(expected)

    def test_cost_accounting(self, prices, config):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = analyze_backtest_performance(run_execution(prices, current))

        assert result.total_transaction_cost == pytest.approx(
            result.initial_transaction_cost + result.rebalance_transaction_cost
        )

    def test_transaction_cost_fraction(self, prices, config):
        current = replace(
            config,
            transaction_cost_bps=10.0,
        )

        result = analyze_backtest_performance(run_execution(prices, current))

        assert result.transaction_cost_fraction == pytest.approx(
            result.total_transaction_cost / 100_000.0
        )

    def test_no_rebalance_turnover_for_buy_hold(self, performance):
        assert performance.annualized_rebalance_turnover == 0.0

    def test_annualized_rebalance_turnover(self, prices, config):
        prices = prices.assign(
            B=[
                100.0,
                101.0,
                102.0,
                100.0,
                90.0,
                95.0,
                100.0,
                105.0,
                110.0,
            ]
        )

        current = replace(
            config,
            rebalance_frequency="daily",
            transaction_cost_bps=10.0,
        )

        execution = run_execution(prices, current)

        result = analyze_backtest_performance(execution)

        expected = execution.gross_turnover.iloc[1:].sum() / result.evaluation_years

        assert result.annualized_rebalance_turnover == (pytest.approx(expected))

    def test_allocation_count(self, performance):
        assert performance.allocation_count == 1
        assert performance.rebalance_count == 0

    def test_fallback_count(self, performance):
        assert performance.fallback_count == 0

    def test_traded_notional(self, performance):
        assert performance.total_traded_notional == pytest.approx(100_000.0)


class TestDegeneratePerformance:
    def test_constant_prices(self, prices, config):
        constant = prices * 0.0 + 100.0

        result = analyze_backtest_performance(run_execution(constant, config))

        assert result.total_return == 0.0
        assert result.annualized_volatility == 0.0
        assert result.sharpe_ratio is None
        assert result.sortino_ratio is None
        assert result.calmar_ratio is None
        assert result.profit_factor is None
        assert result.flat_rate == 1.0

    def test_single_evaluated_interval(self, prices, config):
        result = analyze_backtest_performance(run_execution(prices.iloc[:5], config))

        assert result.observation_count == 1
        assert result.annualized_volatility is None
        assert result.sharpe_ratio is None

    def test_only_positive_returns(self, prices, config):
        rising = prices.copy()

        rising.iloc[:, 0] = 100.0 * 1.01 ** np.arange(len(prices))

        result = analyze_backtest_performance(run_execution(rising, config))

        assert result.maximum_drawdown == 0.0
        assert result.sortino_ratio is None
        assert result.sharpe_ratio is None
        assert result.calmar_ratio is None
        assert result.profit_factor is None
        assert result.win_rate == 1.0

    def test_only_negative_returns(self, prices, config):
        falling = prices.copy()

        falling.iloc[:, 0] = 100.0 * 0.99 ** np.arange(len(prices))

        result = analyze_backtest_performance(run_execution(falling, config))

        assert result.loss_rate == 1.0
        assert result.profit_factor == 0.0
        assert result.maximum_drawdown < 0.0
        assert not result.recovered

    @pytest.mark.parametrize(
        "denominator",
        [0.0, 1e-15, -1e-15],
    )
    def test_unstable_ratio_denominator(self, denominator):
        assert _optional_ratio(1.0, denominator) is None

    def test_valid_ratio(self):
        assert _optional_ratio(3.0, 2.0) == 1.5


class TestValidation:
    def test_invalid_execution(self):
        with pytest.raises(BacktestValidationError):
            analyze_backtest_performance(None)

    def test_inconsistent_returns(self, execution):
        returns = execution.net_returns.copy()
        returns.iloc[0] = 0.90

        invalid = replace(execution, net_returns=returns)

        with pytest.raises(BacktestValidationError):
            analyze_backtest_performance(invalid)

    def test_nonfinite_wealth(self, execution):
        wealth = execution.wealth.copy()
        wealth.iloc[-1] = np.inf

        invalid = replace(execution, wealth=wealth)

        with pytest.raises(BacktestValidationError):
            analyze_backtest_performance(invalid)

    def test_annualized_return_overflow(self, prices, config):
        changed = prices.iloc[:5].copy()
        changed.iloc[-1, 0] = 1e100

        execution = run_execution(changed, config)

        with pytest.raises(BacktestCalculationError):
            analyze_backtest_performance(execution)

    def test_execution_wealth_not_modified(self, execution):
        original = execution.wealth.copy(deep=True)

        analyze_backtest_performance(execution)

        pd.testing.assert_series_equal(
            execution.wealth,
            original,
        )

    def test_execution_returns_not_modified(self, execution):
        original = execution.net_returns.copy(deep=True)

        analyze_backtest_performance(execution)

        pd.testing.assert_series_equal(
            execution.net_returns,
            original,
        )
