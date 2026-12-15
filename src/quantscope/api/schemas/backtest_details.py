"""Detailed historical backtesting response contracts."""

from datetime import datetime

from quantscope.api.schemas.analytics import FinancialMatrix
from quantscope.api.schemas.common import APIModel


class AllocationDecisionResponse(APIModel):
    """Chronological portfolio allocation decision."""

    signal_date: datetime
    execution_date: datetime

    training_start_date: datetime
    training_end_date: datetime
    training_return_count: int

    requested_method: str
    effective_method: str

    used_fallback: bool
    fallback_reason: str | None

    weights: dict[str, float]


class TransactionResponse(APIModel):
    """Executed historical transaction."""

    signal_date: datetime
    execution_date: datetime

    is_initial: bool

    requested_method: str
    effective_method: str
    used_fallback: bool

    wealth_before: float
    wealth_after: float

    purchases: float
    sales: float
    traded_notional: float

    transaction_cost: float
    gross_turnover: float
    target_one_way_turnover: float


class WalkForwardFoldResponse(APIModel):
    """Out-of-sample performance of one historical allocation."""

    fold_number: int

    training_start: datetime
    training_end: datetime
    training_return_count: int

    signal_date: datetime
    execution_date: datetime

    evaluation_start: datetime
    evaluation_end: datetime
    return_count: int

    requested_method: str
    effective_method: str

    used_fallback: bool
    fallback_reason: str | None

    wealth_before_entry: float
    wealth_after_entry: float
    ending_wealth: float

    market_return: float
    net_return: float

    transaction_cost: float
    gross_turnover: float

    profitable: bool


class WalkForwardResponse(APIModel):
    """Chronological strategy evaluation diagnostics."""

    fold_count: int

    profitable_fold_count: int
    profitable_fold_frequency: float
    fallback_fold_count: int

    initial_capital: float
    final_wealth: float

    compounded_net_return: float
    total_transaction_cost: float

    evaluation_return_count: int

    best_fold_number: int
    worst_fold_number: int

    folds: list[WalkForwardFoldResponse]


class BacktestDetailsResponse(APIModel):
    """Detailed execution and allocation histories."""

    estimated_optimization_work: int

    initial_transaction_cost: float
    rebalance_transaction_cost: float
    total_traded_notional: float
    cumulative_gross_turnover: float

    allocations: list[AllocationDecisionResponse]
    transactions: list[TransactionResponse]

    target_weights: FinancialMatrix
    realized_weights: FinancialMatrix
    holdings: FinancialMatrix

    walk_forward: WalkForwardResponse
