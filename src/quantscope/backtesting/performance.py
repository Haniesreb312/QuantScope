"""Historical portfolio performance and risk analytics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.backtesting.exceptions import BacktestCalculationError
from quantscope.backtesting.execution import HistoricalExecutionResult
from quantscope.backtesting.execution_validation import validate_execution_result

RATIO_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class BacktestPerformance:
    """Financial performance and risk of a historical portfolio."""

    initial_capital: float
    initial_invested_wealth: float
    final_wealth: float
    net_profit: float

    observation_count: int
    periods_per_year: int
    evaluation_years: float

    total_return: float
    annualized_return: float
    annualized_arithmetic_return: float
    mean_period_return: float

    annualized_volatility: float | None
    annualized_downside_deviation: float

    sharpe_ratio: float | None
    sortino_ratio: float | None
    calmar_ratio: float | None

    cumulative_returns: pd.Series
    drawdowns: pd.Series
    running_peaks: pd.Series

    maximum_drawdown: float
    mean_drawdown: float
    current_drawdown: float

    drawdown_peak_date: pd.Timestamp
    drawdown_trough_date: pd.Timestamp
    drawdown_recovery_date: pd.Timestamp | None

    drawdown_peak_to_trough_observations: int
    longest_underwater_observations: int

    confidence_level: float
    historical_value_at_risk: float
    historical_expected_shortfall: float
    effective_tail_observations: float

    best_period_return: float
    worst_period_return: float

    profitable_periods: int
    losing_periods: int
    flat_periods: int

    win_rate: float
    loss_rate: float
    flat_rate: float
    profit_factor: float | None

    initial_transaction_cost: float
    rebalance_transaction_cost: float
    total_transaction_cost: float

    transaction_cost_fraction: float
    total_traded_notional: float

    cumulative_gross_turnover: float
    annualized_rebalance_turnover: float

    allocation_count: int
    rebalance_count: int
    fallback_count: int

    @property
    def evaluation_start(self) -> pd.Timestamp:
        """Return the initial execution date."""
        return self.cumulative_returns.index[0]

    @property
    def evaluation_end(self) -> pd.Timestamp:
        """Return the final evaluation date."""
        return self.cumulative_returns.index[-1]

    @property
    def recovered(self) -> bool:
        """Return whether the maximum drawdown has recovered."""
        return self.drawdown_recovery_date is not None

    @property
    def annualized_return_pct(self) -> float:
        """Return compounded annualized performance in percentage terms."""
        return self.annualized_return * 100.0

    @property
    def maximum_drawdown_pct(self) -> float:
        """Return signed maximum drawdown in percentage terms."""
        return self.maximum_drawdown * 100.0

    def to_frame(self) -> pd.DataFrame:
        """Return aligned cumulative return and drawdown series."""
        return pd.concat(
            [
                self.cumulative_returns,
                self.drawdowns,
                self.running_peaks,
            ],
            axis=1,
        )


def _optional_ratio(
    numerator: float,
    denominator: float,
) -> float | None:
    """Calculate a ratio without unstable near-zero denominators."""
    if abs(denominator) <= RATIO_TOLERANCE:
        return None

    result = numerator / denominator

    if not np.isfinite(result):
        raise BacktestCalculationError("Performance ratio exceeded numerical limits.")

    return float(result)


def _calculate_historical_tail_risk(
    returns: np.ndarray,
    confidence_level: float,
) -> tuple[float, float, float]:
    """Calculate empirical loss VaR and fractional-tail Expected Shortfall.

    Losses are defined as negative periodic returns.

    Expected Shortfall averages the worst tail probability mass,
    including a fractional boundary observation when necessary.
    """
    losses = -returns

    value_at_risk = float(
        np.quantile(
            losses,
            confidence_level,
            method="inverted_cdf",
        )
    )

    ordered = np.sort(losses)[::-1]

    tail_count = len(ordered) * (1.0 - confidence_level)

    complete = int(np.floor(tail_count))
    fraction = tail_count - complete

    if complete == 0:
        expected_shortfall = float(ordered[0])
    else:
        expected_shortfall = float((ordered[:complete] / tail_count).sum())

        if fraction > 0.0 and complete < len(ordered):
            expected_shortfall += float(ordered[complete] * (fraction / tail_count))

    if not np.isfinite(value_at_risk):
        raise BacktestCalculationError("Historical Value at Risk is nonfinite.")

    if not np.isfinite(expected_shortfall):
        raise BacktestCalculationError("Historical Expected Shortfall is nonfinite.")

    return (
        value_at_risk,
        expected_shortfall,
        float(tail_count),
    )


def _calculate_longest_underwater(
    drawdowns: np.ndarray,
) -> int:
    """Return the longest consecutive run below a historical peak."""
    longest = 0
    current = 0

    for drawdown in drawdowns:
        if drawdown < 0.0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def _drawdown_details(
    wealth: np.ndarray,
    initial_capital: float,
    index: pd.DatetimeIndex,
) -> tuple[
    np.ndarray,
    np.ndarray,
    pd.Timestamp,
    pd.Timestamp,
    pd.Timestamp | None,
    int,
    int,
]:
    """Calculate historical drawdowns and their chronological details."""
    peaks = np.maximum.accumulate(
        np.concatenate(
            (
                [initial_capital],
                wealth,
            )
        )
    )[1:]

    drawdowns = wealth / peaks - 1.0

    trough_position = int(np.argmin(drawdowns))

    trough_peak = peaks[trough_position]

    prior_wealth = wealth[: trough_position + 1]

    peak_candidates = np.flatnonzero(prior_wealth >= trough_peak)

    peak_position = int(peak_candidates[-1]) if len(peak_candidates) else 0

    recovery_candidates = np.flatnonzero(wealth[trough_position:] >= trough_peak)

    recovery_date = None

    if len(recovery_candidates):
        recovery_position = trough_position + int(recovery_candidates[0])

        recovery_date = index[recovery_position]

    return (
        peaks,
        drawdowns,
        index[peak_position],
        index[trough_position],
        recovery_date,
        trough_position - peak_position,
        _calculate_longest_underwater(drawdowns),
    )


def analyze_backtest_performance(
    execution: HistoricalExecutionResult,
) -> BacktestPerformance:
    """Calculate historical portfolio performance and risk metrics.

    Cumulative performance includes the initial purchase fee.

    Periodic statistical measures use subsequent net returns,
    excluding the separate initial allocation fee.

    Annualization is observation-based rather than calendar-day based.
    """
    execution = validate_execution_result(execution)

    config = execution.config

    capital = execution.initial_capital
    final_wealth = execution.final_wealth

    index = execution.wealth.index

    wealth = execution.wealth.to_numpy(dtype=np.float64)
    returns = execution.net_returns.to_numpy(dtype=np.float64)

    count = len(returns)
    frequency = config.periods_per_year

    evaluation_years = count / frequency

    try:
        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise",
            under="ignore",
        ):
            total_return = final_wealth / capital - 1.0

            annualized_return = float(
                np.expm1((np.log(final_wealth) - np.log(capital)) / evaluation_years)
            )

            mean_return = float((returns / count).sum())

            annualized_arithmetic = mean_return * frequency

            periodic_risk_free = float(np.expm1(np.log1p(config.annual_risk_free_rate) / frequency))

            excess_returns = returns - periodic_risk_free

            mean_excess = float((excess_returns / count).sum())

            volatility = None

            if count >= 2:
                volatility = float(np.std(returns, ddof=1) * np.sqrt(frequency))

            downside = np.minimum(
                excess_returns,
                0.0,
            )

            downside_deviation = float(np.sqrt(np.mean(np.square(downside)) * frequency))

            annualized_excess = mean_excess * frequency

            sharpe_ratio = (
                _optional_ratio(
                    annualized_excess,
                    volatility,
                )
                if volatility is not None
                else None
            )

            sortino_ratio = _optional_ratio(
                annualized_excess,
                downside_deviation,
            )

            cumulative_returns = wealth / capital - 1.0

            (
                peaks,
                drawdowns,
                peak_date,
                trough_date,
                recovery_date,
                drawdown_duration,
                longest_underwater,
            ) = _drawdown_details(
                wealth,
                capital,
                index,
            )

            maximum_drawdown = float(np.min(drawdowns))

            calmar_ratio = _optional_ratio(
                annualized_return,
                abs(maximum_drawdown),
            )

            (
                value_at_risk,
                expected_shortfall,
                tail_count,
            ) = _calculate_historical_tail_risk(
                returns,
                config.confidence_level,
            )

            positive = returns > 0.0
            negative = returns < 0.0

            profitable = int(np.count_nonzero(positive))
            losing = int(np.count_nonzero(negative))
            flat = count - profitable - losing

            gross_positive_returns = float(returns[positive].sum())

            gross_negative_returns = float(-returns[negative].sum())

            profit_factor = _optional_ratio(
                gross_positive_returns,
                gross_negative_returns,
            )

            rebalance_turnover = float(execution.gross_turnover.iloc[1:].sum())

            annualized_turnover = rebalance_turnover / evaluation_years

    except (FloatingPointError, OverflowError) as exc:
        raise BacktestCalculationError(
            "Historical performance calculation exceeded numerical limits."
        ) from exc

    statistics = (
        total_return,
        annualized_return,
        annualized_arithmetic,
        mean_return,
        volatility,
        downside_deviation,
        sharpe_ratio,
        sortino_ratio,
        calmar_ratio,
        maximum_drawdown,
        value_at_risk,
        expected_shortfall,
        profit_factor,
        annualized_turnover,
        execution.total_transaction_cost,
        execution.total_traded_notional,
        execution.cumulative_gross_turnover,
    )

    if any(value is not None and not np.isfinite(value) for value in statistics):
        raise BacktestCalculationError("Historical performance produced nonfinite statistics.")

    if not np.isfinite(cumulative_returns).all():
        raise BacktestCalculationError("Historical cumulative returns are nonfinite.")

    if not np.isfinite(drawdowns).all():
        raise BacktestCalculationError("Historical drawdowns are nonfinite.")

    if (drawdowns < -1.0).any() or (drawdowns > 0.0).any():
        raise BacktestCalculationError("Historical drawdowns are outside supported bounds.")

    return BacktestPerformance(
        initial_capital=capital,
        initial_invested_wealth=execution.initial_invested_wealth,
        final_wealth=final_wealth,
        net_profit=final_wealth - capital,
        observation_count=count,
        periods_per_year=frequency,
        evaluation_years=evaluation_years,
        total_return=float(total_return),
        annualized_return=annualized_return,
        annualized_arithmetic_return=annualized_arithmetic,
        mean_period_return=mean_return,
        annualized_volatility=volatility,
        annualized_downside_deviation=downside_deviation,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        cumulative_returns=pd.Series(
            cumulative_returns,
            index=index,
            name="cumulative_return",
        ),
        drawdowns=pd.Series(
            drawdowns,
            index=index,
            name="drawdown",
        ),
        running_peaks=pd.Series(
            peaks,
            index=index,
            name="running_peak",
        ),
        maximum_drawdown=maximum_drawdown,
        mean_drawdown=float(np.mean(drawdowns)),
        current_drawdown=float(drawdowns[-1]),
        drawdown_peak_date=peak_date,
        drawdown_trough_date=trough_date,
        drawdown_recovery_date=recovery_date,
        drawdown_peak_to_trough_observations=drawdown_duration,
        longest_underwater_observations=longest_underwater,
        confidence_level=config.confidence_level,
        historical_value_at_risk=value_at_risk,
        historical_expected_shortfall=expected_shortfall,
        effective_tail_observations=tail_count,
        best_period_return=float(np.max(returns)),
        worst_period_return=float(np.min(returns)),
        profitable_periods=profitable,
        losing_periods=losing,
        flat_periods=flat,
        win_rate=profitable / count,
        loss_rate=losing / count,
        flat_rate=flat / count,
        profit_factor=profit_factor,
        initial_transaction_cost=execution.initial_transaction_cost,
        rebalance_transaction_cost=execution.rebalance_transaction_cost,
        total_transaction_cost=execution.total_transaction_cost,
        transaction_cost_fraction=(execution.total_transaction_cost / capital),
        total_traded_notional=execution.total_traded_notional,
        cumulative_gross_turnover=execution.cumulative_gross_turnover,
        annualized_rebalance_turnover=annualized_turnover,
        allocation_count=execution.allocation_count,
        rebalance_count=execution.rebalance_count,
        fallback_count=execution.plan.fallback_count,
    )
