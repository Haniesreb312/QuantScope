"""Self-financing transaction costs for historical portfolio execution."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import (
    BacktestExecutionError,
    BacktestValidationError,
)
from quantscope.backtesting.validation import (
    validate_backtest_assets,
    validate_backtest_config,
    validate_backtest_weights,
)

BISECTION_ITERATIONS = 100
ACCOUNTING_TOLERANCE = 1e-10


@dataclass(frozen=True, slots=True)
class TransactionResult:
    """Immutable accounting result for one portfolio allocation."""

    assets: tuple[str, ...]
    previous_values: tuple[float, ...]
    target_values: tuple[float, ...]
    trade_values: tuple[float, ...]

    wealth_before: float
    wealth_after: float

    purchases: float
    sales: float
    traded_notional: float

    transaction_cost: float
    applied_cost_rate: float

    gross_turnover: float
    target_one_way_turnover: float

    is_initial: bool

    @property
    def holdings(self) -> pd.Series:
        """Return independent post-trade asset holdings."""
        return pd.Series(
            self.target_values,
            index=pd.Index(self.assets, name="symbol"),
            name="holding_value",
            dtype=np.float64,
        )

    @property
    def trades(self) -> pd.Series:
        """Return signed executed trades."""
        return pd.Series(
            self.trade_values,
            index=pd.Index(self.assets, name="symbol"),
            name="trade_value",
            dtype=np.float64,
        )

    @property
    def weights(self) -> pd.Series:
        """Return post-trade portfolio weights."""
        return (self.holdings / self.wealth_after).rename("weight")

    @property
    def transaction_cost_fraction(self) -> float:
        """Return fees as a fraction of pre-trade wealth."""
        return self.transaction_cost / self.wealth_before

    @property
    def net_cash_spent(self) -> float:
        """Return cash used by purchases minus sales."""
        return self.purchases - self.sales


def _validate_nonnegative_real(
    value: object,
    name: str,
) -> float:
    """Validate a finite, nonnegative monetary value."""
    if isinstance(value, (bool, np.bool_)):
        raise BacktestValidationError(f"{name} must be a nonnegative real number.")

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise BacktestValidationError(f"{name} must be a nonnegative real number.")

    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise BacktestValidationError(f"{name} cannot be represented as float64.") from exc

    if not np.isfinite(result) or result < 0.0:
        raise BacktestValidationError(f"{name} must be finite and nonnegative.")

    return result


def _validate_holdings(
    holdings: object,
) -> pd.Series:
    """Validate existing long-only monetary asset holdings."""
    if not isinstance(holdings, pd.Series):
        raise BacktestValidationError("Current holdings must be a pandas Series.")

    validate_backtest_assets(holdings.index.tolist())

    if (
        not pd.api.types.is_numeric_dtype(holdings.dtype)
        or pd.api.types.is_bool_dtype(holdings.dtype)
        or pd.api.types.is_complex_dtype(holdings.dtype)
    ):
        raise BacktestValidationError("Current holdings must contain real numeric values.")

    try:
        result = holdings.astype(np.float64).copy(deep=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BacktestValidationError("Current holdings cannot be represented as float64.") from exc

    values = result.to_numpy()

    if not np.isfinite(values).all():
        raise BacktestValidationError("Current holdings must be finite.")

    if (values < 0.0).any():
        raise BacktestValidationError("Current holdings cannot be negative.")

    return result


def _solve_post_trade_fraction(
    current_fractions: np.ndarray,
    target_weights: np.ndarray,
    cost_rate: float,
) -> float:
    """Solve the normalized self-financing accounting equation."""
    if cost_rate == 0.0:
        return 1.0

    lower = 0.0
    upper = 1.0

    for _ in range(BISECTION_ITERATIONS):
        midpoint = (lower + upper) / 2.0

        traded_fraction = float(np.abs(midpoint * target_weights - current_fractions).sum())

        residual = midpoint + cost_rate * traded_fraction - 1.0

        if residual == 0.0:
            return midpoint

        if residual > 0.0:
            upper = midpoint
        else:
            lower = midpoint

    result = (lower + upper) / 2.0

    if not 0.0 < result <= 1.0:
        raise BacktestExecutionError("Transaction cost solver returned invalid wealth.")

    return result


def execute_rebalance(
    current_holdings: pd.Series,
    target_weights: pd.Series,
    config: BacktestConfig,
    *,
    initial_cash: float = 0.0,
) -> TransactionResult:
    """Execute a fully invested, long-only portfolio rebalance.

    Initial allocation starts with cash and zero asset holdings.

    Subsequent allocations are self-financing and have no external
    cash contributions.

    Fees are proportional to actual purchases plus actual sales.

    The target one-way turnover is a weight-change diagnostic.
    Executed gross turnover is actual traded notional divided by
    portfolio wealth before trading.
    """
    config = validate_backtest_config(config)

    holdings = _validate_holdings(current_holdings)

    assets = holdings.index.tolist()

    weights = validate_backtest_weights(
        target_weights,
        assets,
    )

    cash = _validate_nonnegative_real(
        initial_cash,
        "initial_cash",
    )

    previous = holdings.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    target = weights.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    # Remove negligible floating-point error in validated weight sums.
    target /= target.sum()

    is_initial = cash > 0.0

    if is_initial and (previous > 0.0).any():
        raise BacktestValidationError("Initial cash requires zero existing asset holdings.")

    try:
        with np.errstate(over="raise", invalid="raise"):
            invested_wealth = float(previous.sum())
            wealth_before = invested_wealth + cash

    except FloatingPointError as exc:
        raise BacktestExecutionError("Pre-trade wealth exceeds numerical limits.") from exc

    if not np.isfinite(wealth_before) or wealth_before <= 0.0:
        raise BacktestExecutionError("Pre-trade wealth must be finite and positive.")

    rate = config.transaction_cost_rate

    if is_initial and not config.charge_initial_allocation:
        rate = 0.0

    current_fractions = previous / wealth_before

    if is_initial:
        # Exact solution when all pre-trade capital is cash.
        post_fraction = 1.0 / (1.0 + rate)
        target_one_way_turnover = 1.0
    else:
        post_fraction = _solve_post_trade_fraction(
            current_fractions,
            target,
            rate,
        )

        target_one_way_turnover = float(np.abs(target - current_fractions).sum() / 2.0)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            post_wealth = wealth_before * post_fraction

            final_holdings = post_wealth * target

            trades = final_holdings - previous

            purchases = float(np.maximum(trades, 0.0).sum())

            sales = float(np.maximum(-trades, 0.0).sum())

            traded_notional = purchases + sales
            transaction_cost = rate * traded_notional

            wealth_after = float(final_holdings.sum())

            gross_turnover = traded_notional / wealth_before

    except FloatingPointError as exc:
        raise BacktestExecutionError("Transaction accounting exceeded numerical limits.") from exc

    accounting_values = (
        post_wealth,
        purchases,
        sales,
        traded_notional,
        transaction_cost,
        wealth_after,
        gross_turnover,
        target_one_way_turnover,
    )

    if not all(np.isfinite(value) for value in accounting_values):
        raise BacktestExecutionError("Transaction accounting produced nonfinite values.")

    if wealth_after <= 0.0:
        raise BacktestExecutionError("Post-trade wealth must be positive.")

    if ((target > 0.0) & (final_holdings <= 0.0)).any():
        raise BacktestExecutionError("A positive target holding underflowed.")

    normalized_balance = wealth_after / wealth_before + transaction_cost / wealth_before

    if not np.isclose(
        normalized_balance,
        1.0,
        rtol=0.0,
        atol=ACCOUNTING_TOLERANCE,
    ):
        raise BacktestExecutionError("Self-financing wealth accounting failed.")

    normalized_cash_balance = (
        purchases / wealth_before
        - sales / wealth_before
        + transaction_cost / wealth_before
        - cash / wealth_before
    )

    if not np.isclose(
        normalized_cash_balance,
        0.0,
        rtol=0.0,
        atol=ACCOUNTING_TOLERANCE,
    ):
        raise BacktestExecutionError("Self-financing cash accounting failed.")

    return TransactionResult(
        assets=tuple(assets),
        previous_values=tuple(float(value) for value in previous),
        target_values=tuple(float(value) for value in final_holdings),
        trade_values=tuple(float(value) for value in trades),
        wealth_before=wealth_before,
        wealth_after=wealth_after,
        purchases=purchases,
        sales=sales,
        traded_notional=traded_notional,
        transaction_cost=transaction_cost,
        applied_cost_rate=rate,
        gross_turnover=gross_turnover,
        target_one_way_turnover=target_one_way_turnover,
        is_initial=is_initial,
    )
