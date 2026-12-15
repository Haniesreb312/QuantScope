"""Serialization of detailed historical strategy diagnostics."""

from quantscope.api.schemas.backtest_details import (
    AllocationDecisionResponse,
    BacktestDetailsResponse,
    TransactionResponse,
    WalkForwardFoldResponse,
    WalkForwardResponse,
)
from quantscope.api.serialization import (
    frame_to_records,
    to_json_safe,
)
from quantscope.api.services.portfolio import (
    serialize_portfolio_matrix,
)
from quantscope.backtesting.service import BacktestResult


def serialize_backtest_details(
    result: BacktestResult,
) -> BacktestDetailsResponse:
    """Expose historical allocation and execution diagnostics."""

    allocations = [
        AllocationDecisionResponse(
            signal_date=decision.signal_date,
            execution_date=decision.execution_date,
            training_start_date=decision.window.training_start_date,
            training_end_date=decision.window.training_end_date,
            training_return_count=decision.training_return_count,
            requested_method=decision.requested_method,
            effective_method=decision.effective_method,
            used_fallback=decision.used_fallback,
            fallback_reason=decision.fallback_reason,
            weights=to_json_safe(decision.weights.to_dict()),
        )
        for decision in result.plan.decisions
    ]

    transactions = [
        TransactionResponse.model_validate(record)
        for record in frame_to_records(result.execution.transactions_frame().reset_index())
    ]

    evaluation = result.walk_forward

    folds = [
        WalkForwardFoldResponse.model_validate(record)
        for record in frame_to_records(evaluation.to_frame().reset_index())
    ]

    walk_forward = WalkForwardResponse(
        fold_count=evaluation.fold_count,
        profitable_fold_count=evaluation.profitable_fold_count,
        profitable_fold_frequency=evaluation.profitable_fold_frequency,
        fallback_fold_count=evaluation.fallback_fold_count,
        initial_capital=evaluation.initial_capital,
        final_wealth=evaluation.final_wealth,
        compounded_net_return=evaluation.compounded_net_return,
        total_transaction_cost=evaluation.total_transaction_cost,
        evaluation_return_count=evaluation.evaluation_return_count,
        best_fold_number=evaluation.best_fold.fold_number,
        worst_fold_number=evaluation.worst_fold.fold_number,
        folds=folds,
    )

    execution = result.execution

    return BacktestDetailsResponse(
        estimated_optimization_work=(result.plan.estimated_optimization_work),
        initial_transaction_cost=execution.initial_transaction_cost,
        rebalance_transaction_cost=execution.rebalance_transaction_cost,
        total_traded_notional=execution.total_traded_notional,
        cumulative_gross_turnover=execution.cumulative_gross_turnover,
        allocations=allocations,
        transactions=transactions,
        target_weights=serialize_portfolio_matrix(result.plan.target_weights),
        realized_weights=serialize_portfolio_matrix(execution.weights),
        holdings=serialize_portfolio_matrix(execution.holdings),
        walk_forward=walk_forward,
    )
