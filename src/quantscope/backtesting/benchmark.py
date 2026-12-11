"""Historical benchmark and relative portfolio performance analysis."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestDataError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import HistoricalExecutionResult
from quantscope.backtesting.validation import (
    validate_benchmark_prices,
    validate_historical_index,
)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Benchmark wealth and portfolio-relative performance diagnostics."""

    benchmark_name: str
    initial_capital: float
    periods_per_year: int

    benchmark_wealth: pd.Series
    benchmark_returns: pd.Series
    portfolio_cumulative_returns: pd.Series
    benchmark_cumulative_returns: pd.Series

    active_returns: pd.Series
    relative_wealth: pd.Series

    portfolio_total_return: float
    benchmark_total_return: float
    excess_total_return: float
    relative_total_return: float

    annualized_tracking_error: float | None
    information_ratio: float | None
    correlation: float | None
    beta: float | None

    outperformance_frequency: float
    underperformance_frequency: float
    equal_performance_frequency: float

    @property
    def observation_count(self) -> int:
        """Return the number of comparable return observations."""
        return len(self.benchmark_returns)

    @property
    def benchmark_final_wealth(self) -> float:
        """Return final benchmark wealth."""
        return float(self.benchmark_wealth.iloc[-1])

    @property
    def evaluation_start(self) -> pd.Timestamp:
        """Return the initial benchmark investment date."""
        return self.benchmark_wealth.index[0]

    @property
    def evaluation_end(self) -> pd.Timestamp:
        """Return the final benchmark evaluation date."""
        return self.benchmark_wealth.index[-1]

    def to_frame(self) -> pd.DataFrame:
        """Return aligned cumulative performance series."""
        return pd.concat(
            [
                self.benchmark_wealth,
                self.portfolio_cumulative_returns,
                self.benchmark_cumulative_returns,
                self.relative_wealth,
            ],
            axis=1,
        )


def _validate_execution_result(
    execution: object,
) -> HistoricalExecutionResult:
    """Validate the historical execution input."""
    if not isinstance(execution, HistoricalExecutionResult):
        raise BacktestValidationError("execution must be a HistoricalExecutionResult.")

    if not isinstance(execution.wealth, pd.Series):
        raise BacktestValidationError("Historical wealth must be a pandas Series.")

    validate_historical_index(execution.wealth.index)

    if not isinstance(execution.net_returns, pd.Series):
        raise BacktestValidationError("Historical net returns must be a pandas Series.")

    if not execution.net_returns.index.equals(execution.wealth.index[1:]):
        raise BacktestValidationError("Portfolio returns do not align with portfolio wealth.")

    try:
        wealth = execution.wealth.to_numpy(dtype=np.float64)
        returns = execution.net_returns.to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BacktestValidationError(
            "Portfolio performance cannot be represented as float64."
        ) from exc

    if not np.isfinite(wealth).all() or (wealth <= 0.0).any():
        raise BacktestValidationError("Historical portfolio wealth must be finite and positive.")

    if not np.isfinite(returns).all() or (returns <= -1.0).any():
        raise BacktestValidationError(
            "Historical portfolio returns must be finite and above -100%."
        )

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            reconstructed = wealth[1:] / wealth[:-1] - 1.0
    except FloatingPointError as exc:
        raise BacktestCalculationError(
            "Portfolio return reconstruction exceeded numerical limits."
        ) from exc

    if not np.allclose(
        returns,
        reconstructed,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise BacktestValidationError("Portfolio returns are inconsistent with portfolio wealth.")

    return execution


def _validate_benchmark_name(name: object) -> str:
    """Validate a human-readable benchmark identifier."""
    if not isinstance(name, str):
        raise BacktestValidationError("benchmark_name must be a string.")

    result = name.strip()

    if not result or len(result) > 100:
        raise BacktestValidationError("benchmark_name must contain between 1 and 100 characters.")

    return result


def _align_benchmark_prices(
    benchmark_prices: pd.Series,
    evaluation_index: pd.DatetimeIndex,
) -> pd.Series:
    """Align benchmark observations without filling missing dates."""
    if not isinstance(benchmark_prices, pd.Series):
        raise BacktestDataError("Benchmark prices must be a pandas Series.")

    validate_historical_index(benchmark_prices.index)

    if not evaluation_index.isin(benchmark_prices.index).all():
        raise BacktestDataError("Benchmark is missing required evaluation observations.")

    aligned = benchmark_prices.loc[evaluation_index]

    return validate_benchmark_prices(
        aligned,
        evaluation_index,
    )


def _relative_statistics(
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    periods_per_year: int,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """Calculate tracking error, information ratio, correlation and beta."""
    if len(portfolio_returns) < 2:
        return None, None, None, None

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            active = portfolio_returns - benchmark_returns

            tracking_error = float(np.std(active, ddof=1) * np.sqrt(periods_per_year))

            information_ratio = (
                float(np.mean(active) * periods_per_year / tracking_error)
                if tracking_error > 0.0
                else None
            )

            portfolio_variance = float(np.var(portfolio_returns, ddof=1))

            benchmark_variance = float(np.var(benchmark_returns, ddof=1))

            covariance = float(
                np.cov(
                    portfolio_returns,
                    benchmark_returns,
                    ddof=1,
                )[0, 1]
            )

            beta = covariance / benchmark_variance if benchmark_variance > 0.0 else None

            correlation = None

            if portfolio_variance > 0.0 and benchmark_variance > 0.0:
                denominator = np.sqrt(portfolio_variance) * np.sqrt(benchmark_variance)

                correlation = float(
                    np.clip(
                        covariance / denominator,
                        -1.0,
                        1.0,
                    )
                )

    except FloatingPointError as exc:
        raise BacktestCalculationError(
            "Benchmark-relative statistics exceeded numerical limits."
        ) from exc

    statistics = (
        tracking_error,
        information_ratio,
        correlation,
        beta,
    )

    if any(value is not None and not np.isfinite(value) for value in statistics):
        raise BacktestCalculationError("Benchmark-relative statistics produced nonfinite values.")

    return statistics


def compare_with_benchmark(
    execution: HistoricalExecutionResult,
    benchmark_prices: pd.Series,
    benchmark_name: str = "Benchmark",
) -> BenchmarkResult:
    """Compare a historical portfolio against frictionless buy and hold.

    The benchmark starts with the original portfolio capital.

    Portfolio cumulative performance includes the initial purchase fee.
    Periodic portfolio returns exclude that initial fee, consistent with
    the historical execution engine.

    Tracking error, information ratio, correlation and beta are based
    on aligned subsequent market intervals.

    No benchmark entry or liquidation fees are modeled.
    """
    execution = _validate_execution_result(execution)

    name = _validate_benchmark_name(benchmark_name)

    index = execution.wealth.index

    aligned = _align_benchmark_prices(
        benchmark_prices,
        index,
    )

    capital = execution.initial_capital
    frequency = execution.config.periods_per_year

    prices = aligned.to_numpy(dtype=np.float64)

    portfolio_wealth = execution.wealth.to_numpy(dtype=np.float64)

    portfolio_returns = execution.net_returns.to_numpy(dtype=np.float64)

    try:
        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise",
            under="ignore",
        ):
            benchmark_wealth = capital * (prices / prices[0])

            benchmark_wealth[0] = capital

            benchmark_returns = prices[1:] / prices[:-1] - 1.0

            portfolio_cumulative = portfolio_wealth / capital - 1.0

            benchmark_cumulative = benchmark_wealth / capital - 1.0

            active_returns = portfolio_returns - benchmark_returns

            relative_wealth = portfolio_wealth / benchmark_wealth

            portfolio_total = float(portfolio_cumulative[-1])

            benchmark_total = float(benchmark_cumulative[-1])

            excess_total = portfolio_total - benchmark_total

            relative_total = float(relative_wealth[-1] - 1.0)

    except FloatingPointError as exc:
        raise BacktestCalculationError(
            "Benchmark wealth calculation exceeded numerical limits."
        ) from exc

    arrays = (
        benchmark_wealth,
        benchmark_returns,
        portfolio_cumulative,
        benchmark_cumulative,
        active_returns,
        relative_wealth,
    )

    if not all(np.isfinite(array).all() for array in arrays):
        raise BacktestCalculationError("Benchmark calculation produced nonfinite values.")

    if not np.isfinite(excess_total):
        raise BacktestCalculationError("Excess total return exceeded numerical limits.")

    if (benchmark_wealth <= 0.0).any():
        raise BacktestCalculationError("Benchmark wealth must remain positive.")

    if (benchmark_returns <= -1.0).any():
        raise BacktestCalculationError("Benchmark returns must remain above -100%.")

    if (relative_wealth <= 0.0).any():
        raise BacktestCalculationError("Relative wealth must remain positive.")

    tracking_error, information_ratio, correlation, beta = _relative_statistics(
        portfolio_returns,
        benchmark_returns,
        frequency,
    )

    equal = np.isclose(
        active_returns,
        0.0,
        atol=1e-12,
        rtol=0.0,
    )

    outperform = (active_returns > 0.0) & ~equal
    underperform = (active_returns < 0.0) & ~equal

    return BenchmarkResult(
        benchmark_name=name,
        initial_capital=capital,
        periods_per_year=frequency,
        benchmark_wealth=pd.Series(
            benchmark_wealth,
            index=index,
            name="benchmark_wealth",
        ),
        benchmark_returns=pd.Series(
            benchmark_returns,
            index=index[1:],
            name="benchmark_return",
        ),
        portfolio_cumulative_returns=pd.Series(
            portfolio_cumulative,
            index=index,
            name="portfolio_cumulative_return",
        ),
        benchmark_cumulative_returns=pd.Series(
            benchmark_cumulative,
            index=index,
            name="benchmark_cumulative_return",
        ),
        active_returns=pd.Series(
            active_returns,
            index=index[1:],
            name="active_return",
        ),
        relative_wealth=pd.Series(
            relative_wealth,
            index=index,
            name="relative_wealth",
        ),
        portfolio_total_return=portfolio_total,
        benchmark_total_return=benchmark_total,
        excess_total_return=excess_total,
        relative_total_return=relative_total,
        annualized_tracking_error=tracking_error,
        information_ratio=information_ratio,
        correlation=correlation,
        beta=beta,
        outperformance_frequency=float(np.mean(outperform)),
        underperformance_frequency=float(np.mean(underperform)),
        equal_performance_frequency=float(np.mean(equal)),
    )
