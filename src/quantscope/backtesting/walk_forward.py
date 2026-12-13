"""Out-of-sample evaluation of chronological portfolio allocations."""

from dataclasses import dataclass
from math import fsum

import numpy as np
import pandas as pd

from quantscope.backtesting.exceptions import (
    BacktestCalculationError,
    BacktestValidationError,
)
from quantscope.backtesting.execution import HistoricalExecutionResult
from quantscope.backtesting.execution_validation import validate_execution_result


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Out-of-sample performance attributed to one allocation."""

    fold_number: int

    training_start: pd.Timestamp
    training_end: pd.Timestamp
    training_return_count: int

    signal_date: pd.Timestamp
    execution_date: pd.Timestamp

    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp
    return_count: int

    requested_method: str
    effective_method: str
    fallback_reason: str | None

    assets: tuple[str, ...]
    target_weight_values: tuple[float, ...]

    wealth_before_entry: float
    wealth_after_entry: float
    ending_wealth: float

    market_return: float
    net_return: float

    transaction_cost: float
    gross_turnover: float

    @property
    def used_fallback(self) -> bool:
        """Return whether the allocation used a fallback method."""
        return self.requested_method != self.effective_method

    @property
    def profitable(self) -> bool:
        """Return whether the fold generated positive net performance."""
        return self.net_return > 0.0

    @property
    def target_weights(self) -> pd.Series:
        """Return independent labeled allocation weights."""
        return pd.Series(
            self.target_weight_values,
            index=pd.Index(self.assets, name="symbol"),
            name="weight",
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Complete chronological evaluation of historical allocations."""

    folds: tuple[WalkForwardFold, ...]

    initial_capital: float
    final_wealth: float

    compounded_net_return: float
    total_transaction_cost: float

    evaluation_return_count: int

    @property
    def fold_count(self) -> int:
        """Return the number of evaluated allocation decisions."""
        return len(self.folds)

    @property
    def profitable_fold_count(self) -> int:
        """Return the number of profitable allocation folds."""
        return sum(fold.profitable for fold in self.folds)

    @property
    def profitable_fold_frequency(self) -> float:
        """Return the fraction of profitable allocation folds."""
        return self.profitable_fold_count / self.fold_count

    @property
    def fallback_fold_count(self) -> int:
        """Return the number of fallback allocation folds."""
        return sum(fold.used_fallback for fold in self.folds)

    @property
    def best_fold(self) -> WalkForwardFold:
        """Return the fold with the highest net return."""
        return max(self.folds, key=lambda fold: fold.net_return)

    @property
    def worst_fold(self) -> WalkForwardFold:
        """Return the fold with the lowest net return."""
        return min(self.folds, key=lambda fold: fold.net_return)

    @property
    def evaluation_start(self) -> pd.Timestamp:
        """Return the initial execution date."""
        return self.folds[0].execution_date

    @property
    def evaluation_end(self) -> pd.Timestamp:
        """Return the final evaluation date."""
        return self.folds[-1].evaluation_end

    def to_frame(self) -> pd.DataFrame:
        """Return chronological fold-level diagnostics."""
        records = []

        for fold in self.folds:
            records.append(
                {
                    "fold_number": fold.fold_number,
                    "training_start": fold.training_start,
                    "training_end": fold.training_end,
                    "training_return_count": fold.training_return_count,
                    "signal_date": fold.signal_date,
                    "execution_date": fold.execution_date,
                    "evaluation_start": fold.evaluation_start,
                    "evaluation_end": fold.evaluation_end,
                    "return_count": fold.return_count,
                    "requested_method": fold.requested_method,
                    "effective_method": fold.effective_method,
                    "used_fallback": fold.used_fallback,
                    "fallback_reason": fold.fallback_reason,
                    "wealth_before_entry": fold.wealth_before_entry,
                    "wealth_after_entry": fold.wealth_after_entry,
                    "ending_wealth": fold.ending_wealth,
                    "market_return": fold.market_return,
                    "net_return": fold.net_return,
                    "transaction_cost": fold.transaction_cost,
                    "gross_turnover": fold.gross_turnover,
                    "profitable": fold.profitable,
                }
            )

        return pd.DataFrame.from_records(records).set_index("fold_number")

    @property
    def target_weights(self) -> pd.DataFrame:
        """Return target weights indexed by historical execution dates."""
        return pd.DataFrame(
            [fold.target_weight_values for fold in self.folds],
            index=pd.DatetimeIndex(
                [fold.execution_date for fold in self.folds],
                name="execution_date",
            ),
            columns=pd.Index(
                self.folds[0].assets,
                name="symbol",
            ),
            dtype=np.float64,
        )


def _calculate_fold_return(
    ending_wealth: float,
    starting_wealth: float,
) -> float:
    """Calculate a finite holding-period return."""
    if (
        not np.isfinite(starting_wealth)
        or not np.isfinite(ending_wealth)
        or starting_wealth <= 0.0
        or ending_wealth <= 0.0
    ):
        raise BacktestCalculationError("Walk-forward wealth must be finite and positive.")

    result = ending_wealth / starting_wealth - 1.0

    if not np.isfinite(result) or result <= -1.0:
        raise BacktestCalculationError("Walk-forward return exceeded numerical limits.")

    return float(result)


def analyze_walk_forward(
    execution: HistoricalExecutionResult,
) -> WalkForwardResult:
    """Attribute historical performance to nonoverlapping allocations.

    Each fold begins with its own entry transaction.

    The fold ends immediately before the next allocation transaction,
    or at final marked-to-market wealth for the last allocation.

    Market returns exclude entry fees. Net fold returns include them.

    Shared boundary dates do not duplicate market return intervals.
    No strategy parameters are fitted using evaluation-period returns.
    """
    execution = validate_execution_result(execution)

    allocations = execution.allocations

    if not allocations:
        raise BacktestValidationError("Walk-forward evaluation requires executed allocations.")

    if len(allocations) != execution.plan.decision_count:
        raise BacktestValidationError("Executed allocation count does not match allocation plan.")

    index = execution.wealth.index

    execution_dates = pd.DatetimeIndex([item.execution_date for item in allocations])

    if not execution_dates.is_unique or not execution_dates.is_monotonic_increasing:
        raise BacktestValidationError("Walk-forward execution dates must be strictly increasing.")

    if execution_dates[0] != index[0]:
        raise BacktestValidationError("Initial allocation must match the evaluation start.")

    positions = index.get_indexer(execution_dates)

    if (positions < 0).any():
        raise BacktestValidationError("Allocation dates are missing from the wealth history.")

    if positions[-1] >= len(index) - 1:
        raise BacktestValidationError("Final allocation requires a subsequent market interval.")

    folds = []

    for number, allocation in enumerate(allocations):
        decision = allocation.decision
        transaction = allocation.transaction

        if decision != execution.plan.decisions[number]:
            raise BacktestValidationError("Executed decision does not match the allocation plan.")

        start = int(positions[number])

        if number + 1 < len(allocations):
            end = int(positions[number + 1])

            ending_wealth = allocations[number + 1].transaction.wealth_before
        else:
            end = len(index) - 1
            ending_wealth = execution.final_wealth

        if end <= start:
            raise BacktestValidationError("Walk-forward folds require positive evaluation lengths.")

        if decision.window.training_end_date != decision.signal_date:
            raise BacktestValidationError("Training observations do not end at the signal date.")

        if decision.signal_date >= index[start]:
            raise BacktestValidationError("Walk-forward signal must precede execution.")

        market_return = _calculate_fold_return(
            ending_wealth,
            transaction.wealth_after,
        )

        net_return = _calculate_fold_return(
            ending_wealth,
            transaction.wealth_before,
        )

        fold = WalkForwardFold(
            fold_number=number + 1,
            training_start=decision.window.training_start_date,
            training_end=decision.window.training_end_date,
            training_return_count=decision.training_return_count,
            signal_date=decision.signal_date,
            execution_date=decision.execution_date,
            evaluation_start=index[start + 1],
            evaluation_end=index[end],
            return_count=end - start,
            requested_method=decision.requested_method,
            effective_method=decision.effective_method,
            fallback_reason=decision.fallback_reason,
            assets=decision.assets,
            target_weight_values=decision.weight_values,
            wealth_before_entry=transaction.wealth_before,
            wealth_after_entry=transaction.wealth_after,
            ending_wealth=ending_wealth,
            market_return=market_return,
            net_return=net_return,
            transaction_cost=transaction.transaction_cost,
            gross_turnover=transaction.gross_turnover,
        )

        folds.append(fold)

    return_count = sum(fold.return_count for fold in folds)

    if return_count != execution.evaluation_return_count:
        raise BacktestCalculationError(
            "Walk-forward evaluation does not cover all return intervals."
        )

    total_cost = fsum(fold.transaction_cost for fold in folds)

    if not np.isclose(
        total_cost,
        execution.total_transaction_cost,
        rtol=1e-10,
        atol=0.0,
    ):
        raise BacktestCalculationError("Walk-forward transaction costs do not reconcile.")

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            compounded = float(np.expm1(fsum(np.log1p(fold.net_return) for fold in folds)))

    except (FloatingPointError, OverflowError) as exc:
        raise BacktestCalculationError(
            "Walk-forward compounding exceeded numerical limits."
        ) from exc

    if not np.isfinite(compounded):
        raise BacktestCalculationError("Walk-forward compounded return must be finite.")

    if not np.isclose(
        compounded,
        execution.total_return,
        rtol=1e-10,
        atol=1e-10,
    ):
        raise BacktestCalculationError(
            "Walk-forward performance does not reconcile with total return."
        )

    return WalkForwardResult(
        folds=tuple(folds),
        initial_capital=execution.initial_capital,
        final_wealth=execution.final_wealth,
        compounded_net_return=compounded,
        total_transaction_cost=total_cost,
        evaluation_return_count=return_count,
    )
