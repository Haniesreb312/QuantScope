"""Unified historical portfolio backtesting service."""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.analytics.market_data import (
    get_price_matrix,
    normalize_symbols,
)
from quantscope.backtesting.allocation import (
    AllocationPlan,
    FallbackPolicy,
    build_allocation_plan,
    validate_fallback_policy,
)
from quantscope.backtesting.benchmark import (
    BenchmarkResult,
    compare_with_benchmark,
)
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestDataError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import (
    HistoricalExecutionResult,
    execute_historical_portfolio,
)
from quantscope.backtesting.performance import (
    BacktestPerformance,
    analyze_backtest_performance,
)
from quantscope.backtesting.validation import (
    validate_backtest_config,
    validate_backtest_prices,
)
from quantscope.backtesting.walk_forward import (
    WalkForwardResult,
    analyze_walk_forward,
)


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Complete historical portfolio backtesting result."""

    config: BacktestConfig
    plan: AllocationPlan
    execution: HistoricalExecutionResult
    performance: BacktestPerformance
    walk_forward: WalkForwardResult
    benchmark: BenchmarkResult | None

    historical_start: pd.Timestamp
    historical_end: pd.Timestamp
    historical_observation_count: int

    @property
    def assets(self) -> tuple[str, ...]:
        """Return ordered portfolio asset symbols."""
        return self.plan.assets

    @property
    def asset_count(self) -> int:
        """Return portfolio asset count."""
        return len(self.assets)

    @property
    def evaluation_start(self) -> pd.Timestamp:
        """Return initial historical execution date."""
        return self.execution.evaluation_start

    @property
    def evaluation_end(self) -> pd.Timestamp:
        """Return final evaluation date."""
        return self.execution.evaluation_end

    @property
    def evaluation_return_count(self) -> int:
        """Return evaluated historical market intervals."""
        return self.execution.evaluation_return_count

    @property
    def final_wealth(self) -> float:
        """Return final historical portfolio wealth."""
        return self.execution.final_wealth

    @property
    def total_return(self) -> float:
        """Return cumulative net investment performance."""
        return self.performance.total_return

    @property
    def has_benchmark(self) -> bool:
        """Return whether benchmark analysis is available."""
        return self.benchmark is not None

    @property
    def fallback_count(self) -> int:
        """Return the number of alternative allocation decisions."""
        return self.plan.fallback_count

    def summary(self) -> dict[str, object]:
        """Return a compact serializable financial summary."""
        result = {
            "method": self.config.method,
            "window_type": self.config.window_type,
            "rebalance_frequency": self.config.rebalance_frequency,
            "price_field": self.config.price_field,
            "assets": list(self.assets),
            "asset_count": self.asset_count,
            "historical_start": self.historical_start.date().isoformat(),
            "historical_end": self.historical_end.date().isoformat(),
            "historical_observations": self.historical_observation_count,
            "evaluation_start": self.evaluation_start.date().isoformat(),
            "evaluation_end": self.evaluation_end.date().isoformat(),
            "evaluation_returns": self.evaluation_return_count,
            "initial_capital": self.config.initial_capital,
            "final_wealth": self.final_wealth,
            "total_return": self.total_return,
            "annualized_return": self.performance.annualized_return,
            "annualized_volatility": self.performance.annualized_volatility,
            "sharpe_ratio": self.performance.sharpe_ratio,
            "sortino_ratio": self.performance.sortino_ratio,
            "calmar_ratio": self.performance.calmar_ratio,
            "maximum_drawdown": self.performance.maximum_drawdown,
            "historical_var": self.performance.historical_value_at_risk,
            "historical_expected_shortfall": (self.performance.historical_expected_shortfall),
            "confidence_level": self.config.confidence_level,
            "annual_risk_free_rate": self.config.annual_risk_free_rate,
            "win_rate": self.performance.win_rate,
            "total_transaction_cost": self.performance.total_transaction_cost,
            "annualized_rebalance_turnover": (self.performance.annualized_rebalance_turnover),
            "allocation_count": self.plan.decision_count,
            "rebalance_count": self.execution.rebalance_count,
            "fallback_policy": self.plan.fallback_policy,
            "fallback_count": self.fallback_count,
            "walk_forward_fold_count": self.walk_forward.fold_count,
        }

        if self.benchmark is not None:
            result.update(
                {
                    "benchmark_name": self.benchmark.benchmark_name,
                    "benchmark_total_return": (self.benchmark.benchmark_total_return),
                    "benchmark_final_wealth": (self.benchmark.benchmark_final_wealth),
                    "excess_total_return": self.benchmark.excess_total_return,
                    "relative_total_return": self.benchmark.relative_total_return,
                    "tracking_error": self.benchmark.annualized_tracking_error,
                    "information_ratio": self.benchmark.information_ratio,
                    "beta": self.benchmark.beta,
                    "correlation": self.benchmark.correlation,
                }
            )

        return result

    def performance_frame(self) -> pd.DataFrame:
        """Return aligned wealth and cumulative performance history."""
        series = [
            self.execution.wealth,
            self.performance.cumulative_returns,
            self.performance.drawdowns,
            self.execution.transaction_costs,
            self.execution.gross_turnover,
        ]

        if self.benchmark is not None:
            series.extend(
                [
                    self.benchmark.benchmark_wealth,
                    self.benchmark.benchmark_cumulative_returns,
                    self.benchmark.relative_wealth,
                ]
            )

        return pd.concat(series, axis=1)


def run_backtest(
    prices: pd.DataFrame,
    config: BacktestConfig | None = None,
    custom_weights: pd.Series | None = None,
    *,
    benchmark_prices: pd.Series | None = None,
    benchmark_name: str | None = None,
    fallback_policy: FallbackPolicy = "raise",
) -> BacktestResult:
    """Run the complete historical backtesting pipeline."""
    current = BacktestConfig() if config is None else config
    current = validate_backtest_config(current)

    validate_fallback_policy(fallback_policy, current)

    if benchmark_prices is None and benchmark_name is not None:
        raise BacktestValidationError("benchmark_name requires benchmark_prices.")

    validated = validate_backtest_prices(prices, current)

    plan = build_allocation_plan(
        validated,
        current,
        custom_weights=custom_weights,
        fallback_policy=fallback_policy,
    )

    execution = execute_historical_portfolio(
        validated,
        plan,
        current,
    )

    performance = analyze_backtest_performance(execution)
    walk_forward = analyze_walk_forward(execution)

    benchmark = None

    if benchmark_prices is not None:
        name = "Benchmark" if benchmark_name is None else benchmark_name

        benchmark = compare_with_benchmark(
            execution,
            benchmark_prices,
            name,
        )

    return BacktestResult(
        config=current,
        plan=plan,
        execution=execution,
        performance=performance,
        walk_forward=walk_forward,
        benchmark=benchmark,
        historical_start=validated.index[0],
        historical_end=validated.index[-1],
        historical_observation_count=len(validated),
    )


def run_market_backtest(
    symbols: list[str],
    start: date,
    end: date,
    config: BacktestConfig | None = None,
    custom_weights: pd.Series | None = None,
    *,
    benchmark_symbol: str | None = None,
    fallback_policy: FallbackPolicy = "raise",
) -> BacktestResult:
    """Retrieve historical prices and run a complete backtest.

    A benchmark outside the portfolio is retrieved separately so
    that it does not change the portfolio's investment universe.
    """
    current = BacktestConfig() if config is None else config
    current = validate_backtest_config(current)

    validate_fallback_policy(fallback_policy, current)

    try:
        assets = normalize_symbols(symbols)

        benchmark_name = None

        if benchmark_symbol is not None:
            benchmark_name = normalize_symbols([benchmark_symbol])[0]

        prices = get_price_matrix(
            assets,
            start,
            end,
            price_field=current.price_field,
        )

        benchmark_prices = None

        if benchmark_name is not None:
            if benchmark_name in prices.columns:
                benchmark_prices = prices[benchmark_name]
            else:
                benchmark_matrix = get_price_matrix(
                    [benchmark_name],
                    start,
                    end,
                    price_field=current.price_field,
                )

                benchmark_prices = benchmark_matrix[benchmark_name]

    except AnalyticsError as exc:
        raise BacktestDataError(f"Historical market data retrieval failed: {exc}") from exc

    return run_backtest(
        prices,
        current,
        custom_weights=custom_weights,
        benchmark_prices=benchmark_prices,
        benchmark_name=benchmark_name,
        fallback_policy=fallback_policy,
    )
