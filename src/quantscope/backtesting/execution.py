"""Chronological portfolio wealth execution for historical backtesting."""

from dataclasses import dataclass
from math import fsum

import numpy as np
import pandas as pd

from quantscope.backtesting.allocation import (
    AllocationDecision,
    AllocationPlan,
)
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.costs import (
    TransactionResult,
    execute_rebalance,
)
from quantscope.backtesting.exceptions import (
    BacktestExecutionError,
    BacktestValidationError,
)
from quantscope.backtesting.schedule import build_rebalance_schedule
from quantscope.backtesting.validation import (
    validate_backtest_config,
    validate_backtest_prices,
    validate_backtest_weights,
)
from quantscope.backtesting.windows import build_estimation_window
from quantscope.portfolio.exceptions import PortfolioError


@dataclass(frozen=True, slots=True)
class ExecutedAllocation:
    """One historical allocation and its executed transaction."""

    decision: AllocationDecision
    transaction: TransactionResult

    @property
    def execution_date(self) -> pd.Timestamp:
        """Return the date of the executed allocation."""
        return self.decision.execution_date

    @property
    def execution_position(self) -> int:
        """Return the original historical execution position."""
        return self.decision.execution_position

    @property
    def is_initial(self) -> bool:
        """Return whether this is the initial investment."""
        return self.transaction.is_initial


@dataclass(frozen=True, slots=True)
class HistoricalExecutionResult:
    """Historical portfolio holdings, wealth and transaction accounting."""

    config: BacktestConfig
    plan: AllocationPlan
    wealth: pd.Series
    holdings: pd.DataFrame
    weights: pd.DataFrame
    market_returns: pd.Series
    net_returns: pd.Series
    transaction_costs: pd.Series
    gross_turnover: pd.Series
    allocations: tuple[ExecutedAllocation, ...]

    @property
    def assets(self) -> tuple[str, ...]:
        """Return the ordered portfolio assets."""
        return self.plan.assets

    @property
    def initial_capital(self) -> float:
        """Return original capital before the initial purchase."""
        return self.config.initial_capital

    @property
    def initial_invested_wealth(self) -> float:
        """Return capital invested after initial transaction fees."""
        return float(self.wealth.iloc[0])

    @property
    def final_wealth(self) -> float:
        """Return final marked-to-market portfolio wealth."""
        return float(self.wealth.iloc[-1])

    @property
    def total_return(self) -> float:
        """Return total performance including the initial allocation fee."""
        return self.final_wealth / self.initial_capital - 1.0

    @property
    def initial_transaction_cost(self) -> float:
        """Return the initial portfolio purchase fee."""
        return self.allocations[0].transaction.transaction_cost

    @property
    def total_transaction_cost(self) -> float:
        """Return cumulative monetary transaction costs."""
        return fsum(allocation.transaction.transaction_cost for allocation in self.allocations)

    @property
    def rebalance_transaction_cost(self) -> float:
        """Return transaction costs after the initial purchase."""
        return fsum(allocation.transaction.transaction_cost for allocation in self.allocations[1:])

    @property
    def total_traded_notional(self) -> float:
        """Return total absolute purchases and sales."""
        return fsum(allocation.transaction.traded_notional for allocation in self.allocations)

    @property
    def cumulative_gross_turnover(self) -> float:
        """Return the sum of event-level executed turnover fractions."""
        return fsum(allocation.transaction.gross_turnover for allocation in self.allocations)

    @property
    def allocation_count(self) -> int:
        """Return the number of executed allocation events."""
        return len(self.allocations)

    @property
    def rebalance_count(self) -> int:
        """Return allocation events after the initial purchase."""
        return self.allocation_count - 1

    @property
    def evaluation_return_count(self) -> int:
        """Return the number of evaluated market intervals."""
        return len(self.net_returns)

    @property
    def evaluation_start(self) -> pd.Timestamp:
        """Return the initial portfolio execution date."""
        return self.wealth.index[0]

    @property
    def evaluation_end(self) -> pd.Timestamp:
        """Return the final marked-to-market date."""
        return self.wealth.index[-1]

    def transactions_frame(self) -> pd.DataFrame:
        """Return a tabular record of executed historical transactions."""
        records = []

        for allocation in self.allocations:
            decision = allocation.decision
            transaction = allocation.transaction

            records.append(
                {
                    "signal_date": decision.signal_date,
                    "execution_date": decision.execution_date,
                    "is_initial": allocation.is_initial,
                    "requested_method": decision.requested_method,
                    "effective_method": decision.effective_method,
                    "used_fallback": decision.used_fallback,
                    "wealth_before": transaction.wealth_before,
                    "wealth_after": transaction.wealth_after,
                    "purchases": transaction.purchases,
                    "sales": transaction.sales,
                    "traded_notional": transaction.traded_notional,
                    "transaction_cost": transaction.transaction_cost,
                    "gross_turnover": transaction.gross_turnover,
                    "target_one_way_turnover": (transaction.target_one_way_turnover),
                }
            )

        return pd.DataFrame.from_records(records).set_index("execution_date")


def _validate_execution_plan(
    prices: pd.DataFrame,
    plan: AllocationPlan,
    config: BacktestConfig,
) -> None:
    """Validate allocation chronology before historical execution."""
    if not isinstance(plan, AllocationPlan):
        raise BacktestValidationError("plan must be an AllocationPlan instance.")

    if plan.config != config:
        raise BacktestValidationError("Allocation plan configuration does not match execution.")

    assets = tuple(prices.columns.tolist())

    if plan.assets != assets:
        raise BacktestValidationError("Allocation plan assets do not match historical prices.")

    expected_schedule = build_rebalance_schedule(
        prices.index,
        config,
    )

    if plan.schedule != expected_schedule:
        raise BacktestValidationError("Allocation schedule does not match historical observations.")

    if len(plan.decisions) != expected_schedule.event_count:
        raise BacktestValidationError("Allocation decision count does not match schedule.")

    for decision, event in zip(
        plan.decisions,
        expected_schedule.events,
        strict=True,
    ):
        if not isinstance(decision, AllocationDecision):
            raise BacktestValidationError("Invalid historical allocation decision.")

        if decision.event != event:
            raise BacktestValidationError("Allocation decision does not match its schedule event.")

        if decision.assets != assets:
            raise BacktestValidationError("Allocation decision assets do not match the portfolio.")

        expected_window = build_estimation_window(
            prices.index,
            event.signal_position,
            config,
        )

        if decision.window != expected_window:
            raise BacktestValidationError(
                "Allocation decision contains an invalid training window."
            )

        if len(decision.weight_values) != len(assets):
            raise BacktestValidationError("Allocation weight count does not match asset count.")

        try:
            weights = validate_backtest_weights(
                decision.weights,
                list(assets),
            )

            config.constraints.validate(weights)

        except PortfolioError as exc:
            raise BacktestValidationError(
                "Allocation decision violates portfolio constraints."
            ) from exc


def _apply_asset_growth(
    holdings: np.ndarray,
    previous_prices: np.ndarray,
    current_prices: np.ndarray,
) -> np.ndarray:
    """Mark existing holdings to market using observed price ratios."""
    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            growth = current_prices / previous_prices
            result = holdings * growth

    except FloatingPointError as exc:
        raise BacktestExecutionError("Historical asset growth exceeded numerical limits.") from exc

    if not np.isfinite(growth).all() or (growth <= 0.0).any():
        raise BacktestExecutionError("Historical asset growth must be finite and positive.")

    if not np.isfinite(result).all() or (result < 0.0).any():
        raise BacktestExecutionError("Historical holdings became invalid.")

    if ((holdings > 0.0) & (result <= 0.0)).any():
        raise BacktestExecutionError("A positive historical holding underflowed.")

    return result


def _calculate_wealth(holdings: np.ndarray) -> float:
    """Calculate finite positive portfolio wealth."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            wealth = float(holdings.sum())

    except FloatingPointError as exc:
        raise BacktestExecutionError(
            "Historical portfolio wealth exceeded numerical limits."
        ) from exc

    if not np.isfinite(wealth) or wealth <= 0.0:
        raise BacktestExecutionError("Historical portfolio wealth must remain finite and positive.")

    return wealth


def _calculate_period_return(
    current_wealth: float,
    previous_wealth: float,
) -> float:
    """Calculate a finite return between positive wealth observations."""
    result = current_wealth / previous_wealth - 1.0

    if not np.isfinite(result) or result <= -1.0:
        raise BacktestExecutionError("Historical portfolio return exceeded numerical limits.")

    return result


def execute_historical_portfolio(
    prices: pd.DataFrame,
    plan: AllocationPlan,
    config: BacktestConfig,
) -> HistoricalExecutionResult:
    """Execute historical portfolio decisions in chronological order.

    Existing holdings earn the market return into each observation.
    Any scheduled allocation then executes using the resulting wealth.

    The wealth series starts at initial post-purchase invested wealth.
    Net interval returns therefore exclude the initial purchase fee.
    Total return explicitly includes that fee through original capital.

    No terminal liquidation is performed.
    """
    config = validate_backtest_config(config)

    validated = validate_backtest_prices(
        prices,
        config,
    )

    _validate_execution_plan(
        validated,
        plan,
        config,
    )

    assets = list(plan.assets)

    values = validated.to_numpy(dtype=np.float64)

    start = plan.initial_decision.execution_position

    evaluation_index = validated.index[start:]
    period_count = len(evaluation_index)

    holding_history = np.zeros(
        (period_count, len(assets)),
        dtype=np.float64,
    )

    weight_history = np.zeros_like(holding_history)

    wealth_history = np.zeros(
        period_count,
        dtype=np.float64,
    )

    cost_history = np.zeros(
        period_count,
        dtype=np.float64,
    )

    turnover_history = np.zeros(
        period_count,
        dtype=np.float64,
    )

    market_return_history = np.zeros(
        period_count - 1,
        dtype=np.float64,
    )

    net_return_history = np.zeros_like(market_return_history)

    decisions_by_position = {decision.execution_position: decision for decision in plan.decisions}

    executed_allocations = []

    initial = execute_rebalance(
        pd.Series(
            np.zeros(len(assets)),
            index=assets,
            dtype=np.float64,
        ),
        plan.initial_decision.weights,
        config,
        initial_cash=config.initial_capital,
    )

    current_holdings = np.array(
        initial.target_values,
        dtype=np.float64,
    )

    executed_allocations.append(
        ExecutedAllocation(
            decision=plan.initial_decision,
            transaction=initial,
        )
    )

    wealth_history[0] = initial.wealth_after
    holding_history[0] = current_holdings

    weight_history[0] = current_holdings / initial.wealth_after

    cost_history[0] = initial.transaction_cost
    turnover_history[0] = initial.gross_turnover

    for offset in range(1, period_count):
        position = start + offset

        previous_wealth = float(wealth_history[offset - 1])

        current_holdings = _apply_asset_growth(
            current_holdings,
            values[position - 1],
            values[position],
        )

        wealth_before_trade = _calculate_wealth(current_holdings)

        market_return_history[offset - 1] = _calculate_period_return(
            wealth_before_trade,
            previous_wealth,
        )

        decision = decisions_by_position.get(position)

        if decision is not None:
            transaction = execute_rebalance(
                pd.Series(
                    current_holdings,
                    index=assets,
                    dtype=np.float64,
                ),
                decision.weights,
                config,
            )

            current_holdings = np.array(
                transaction.target_values,
                dtype=np.float64,
            )

            cost_history[offset] = transaction.transaction_cost

            turnover_history[offset] = transaction.gross_turnover

            executed_allocations.append(
                ExecutedAllocation(
                    decision=decision,
                    transaction=transaction,
                )
            )

        current_wealth = _calculate_wealth(current_holdings)

        wealth_history[offset] = current_wealth

        holding_history[offset] = current_holdings

        weight_history[offset] = current_holdings / current_wealth

        net_return_history[offset - 1] = _calculate_period_return(
            current_wealth,
            previous_wealth,
        )

    if len(executed_allocations) != plan.decision_count:
        raise BacktestExecutionError("Not all scheduled allocations were executed.")

    if not np.isfinite(weight_history).all():
        raise BacktestExecutionError("Historical portfolio weights contain nonfinite values.")

    if not np.allclose(
        weight_history.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0.0,
    ):
        raise BacktestExecutionError("Historical portfolio weights do not sum to one.")

    columns = pd.Index(assets, name="symbol")

    return HistoricalExecutionResult(
        config=config,
        plan=plan,
        wealth=pd.Series(
            wealth_history,
            index=evaluation_index,
            name="wealth",
        ),
        holdings=pd.DataFrame(
            holding_history,
            index=evaluation_index,
            columns=columns,
        ),
        weights=pd.DataFrame(
            weight_history,
            index=evaluation_index,
            columns=columns,
        ),
        market_returns=pd.Series(
            market_return_history,
            index=evaluation_index[1:],
            name="market_return",
        ),
        net_returns=pd.Series(
            net_return_history,
            index=evaluation_index[1:],
            name="net_return",
        ),
        transaction_costs=pd.Series(
            cost_history,
            index=evaluation_index,
            name="transaction_cost",
        ),
        gross_turnover=pd.Series(
            turnover_history,
            index=evaluation_index,
            name="gross_turnover",
        ),
        allocations=tuple(executed_allocations),
    )
