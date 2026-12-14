 # Historical Portfolio Backtesting

## Overview

QuantScope provides a chronological portfolio backtesting engine
for evaluating historical investment strategies using market data,
portfolio optimization, transaction accounting, benchmark comparisons,
and out-of-sample allocation diagnostics.

The engine supports both in-memory financial datasets and historical
market observations retrieved from PostgreSQL.

## Features

- Equal-weight portfolio allocation
- Custom-weight portfolio allocation
- Minimum-variance optimization
- Maximum-Sharpe optimization
- Target-return optimization
- Rolling and expanding estimation windows
- Configurable execution delays
- Daily, weekly, monthly, quarterly, and yearly rebalancing
- Buy-and-hold strategies
- Long-only portfolio constraints
- Proportional transaction costs
- Historical wealth and portfolio weight tracking
- Benchmark-relative performance analysis
- Walk-forward allocation evaluation
- Historical risk and drawdown analytics
- Command-line interface and JSON summaries

## Architecture

The backtesting subsystem is organized into independent components.

| Module | Responsibility |
|---|---|
| config.py | Configuration and resource limits |
| validation.py | Historical prices and portfolio validation |
| windows.py | Chronological estimation windows |
| schedule.py | Signal and execution schedules |
| strategies.py | Portfolio strategy interfaces |
| allocation.py | Historical allocation planning |
| costs.py | Transaction costs and turnover accounting |
| execution.py | Historical portfolio execution |
| execution_validation.py | Shared execution-result validation |
| benchmark.py | Benchmark-relative analytics |
| performance.py | Performance and risk statistics |
| walk_forward.py | Allocation-level evaluation |
| service.py | Unified public backtesting interface |

```mermaid
flowchart TD
    A[PostgreSQL or supplied prices] --> B[Historical validation]
    B --> C[Estimation windows and schedules]
    C --> D[Portfolio allocation]
    D --> E[Historical execution]
    E --> F[Performance and risk]
    E --> G[Benchmark comparison]
    E --> H[Walk-forward evaluation]
    F --> I[Backtest result]
    G --> I
    H --> I
    I --> J[CLI and JSON output]
```

## Chronological Methodology

Each portfolio allocation is calculated using historical information
available up to its signal date.

Execution takes place after a configurable observation-based delay.
The newly established portfolio earns returns only after execution.

Training observations are excluded from the evaluated return history.

Rolling estimation windows retain a configurable maximum number
of historical observations. Expanding windows retain all available
historical observations up to the signal date.

This design mitigates direct look-ahead bias in allocation calculations.
It does not eliminate selection bias arising from choosing strategies
or asset universes after observing historical results.

## Transaction Accounting

Transaction costs are expressed in basis points and applied to
the absolute notional value of purchases and sales.

The execution engine solves for feasible post-transaction portfolio
wealth before allocating the remaining capital to target holdings.

Initial allocation costs can be enabled or disabled.

Portfolio wealth, holdings, transaction costs, and turnover are tracked
throughout the evaluation period.

No terminal liquidation is assumed.

## Performance Analytics

The engine reports:

- Total and annualized compounded returns
- Annualized arithmetic returns
- Annualized volatility
- Sharpe ratio
- Sortino ratio
- Calmar ratio
- Maximum, mean, and current drawdown
- Drawdown dates and duration
- Historical Value at Risk
- Historical Expected Shortfall
- Profitable and losing return frequencies
- Profit factor
- Transaction expenses and turnover

Annualization is based on the configured number of observations
per year rather than elapsed calendar days.

Cumulative wealth performance includes the initial transaction fee.
Periodic statistical measures use subsequent net market returns,
excluding the separate initial allocation fee.

Historical VaR uses the empirical inverse cumulative distribution
function. Expected Shortfall uses fractional weighting of the worst
tail probability mass.

Losses are defined as negative returns. Consequently, empirical loss
statistics may be negative when the relevant observations are profitable.

Undefined ratios are represented as None in Python and null in JSON.

## Benchmark Comparisons

Benchmark performance is calculated over the same evaluation dates
as the portfolio, using the same initial capital.

Benchmark investments are frictionless.

Available statistics include:

- Benchmark cumulative returns
- Benchmark terminal wealth
- Excess total return
- Relative wealth and relative total return
- Active returns
- Annualized tracking error
- Information ratio
- Beta
- Correlation
- Outperformance frequency

An external benchmark is not automatically added to the portfolio's
investment universe.

Numerical tolerances prevent unstable statistical ratios when tracking
error or return variance is effectively zero.

## Walk-Forward Evaluation

Each executed allocation defines an evaluation fold.

A fold records its historical training window, signal date, execution
date, target weights, evaluation interval, market return, net return,
transaction costs, and optimization fallback metadata.

Each fold owns its entry transaction fee and the subsequent market
intervals until the next allocation.

Evaluation intervals do not overlap.

Compounding all fold-level net returns reproduces the complete
historical portfolio return, subject to floating-point precision.

This is chronological strategy evaluation, not nested hyperparameter
optimization.

## Optimization Fallback Policy

The default fallback policy is strict: optimization failures are
reported explicitly.

Maximum-Sharpe optimization optionally supports a minimum-variance
fallback when no feasible portfolio has positive expected excess return.

Fallback allocations are identified in the allocation plan, execution
diagnostics, walk-forward folds, and summary output.

Other optimization failures are not silently replaced.

## Command-Line Usage

Run commands from the project root using the configured Python
environment and development PostgreSQL database.

### Default diversified portfolio

```powershell
python scripts/run_backtest.py
```

### Minimum-variance optimization

```powershell
python scripts/run_backtest.py --symbols AAPL MSFT SPY --method minimum_variance --max-weight 0.60
```

### Expanding-window maximum-Sharpe optimization

```powershell
python scripts/run_backtest.py --symbols AAPL MSFT SPY --method maximum_sharpe --window expanding --max-weight 0.60 --risk-free-rate 0.02 --fallback minimum_variance
```

### Custom allocation with an external benchmark

```powershell
python scripts/run_backtest.py --symbols AAPL MSFT --method custom_weight --weights 0.60 0.40 --frequency quarterly --capital 25000 --cost-bps 5 --benchmark SPY
```

### Machine-readable JSON output

```powershell
python scripts/run_backtest.py --symbols AAPL MSFT SPY --json
```

### Historical allocation folds

```powershell
python scripts/run_backtest.py --symbols AAPL MSFT SPY --show-folds
```

### Available options

```powershell
python scripts/run_backtest.py --help
```

## Python Interface

```python
from datetime import date

from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.service import run_market_backtest
from quantscope.portfolio.constraints import PortfolioConstraints

config = BacktestConfig(
    method="minimum_variance",
    initial_capital=100_000.0,
    window_type="expanding",
    rebalance_frequency="monthly",
    transaction_cost_bps=10.0,
    annual_risk_free_rate=0.02,
    constraints=PortfolioConstraints(max_weight=0.60),
)

result = run_market_backtest(
    ["AAPL", "MSFT", "SPY"],
    date(2020, 1, 1),
    date(2025, 1, 1),
    config,
    benchmark_symbol="SPY",
)

print(result.summary())
print(result.performance_frame())
print(result.walk_forward.to_frame())
print(result.plan.target_weights)
```

The database-independent run_backtest function accepts an aligned
historical price DataFrame and an optional benchmark price Series.

Database date ranges use inclusive start dates and exclusive end dates.

## Validation and Testing

The subsystem includes deterministic unit tests, numerical stability
tests, automated CLI tests, independent financial verification scripts,
and isolated PostgreSQL integration tests.

Cross-module consistency tests verify that analytics, simulation,
and backtesting produce equivalent empirical tail-risk statistics
for equivalent return observations.

The PostgreSQL integration environment uses synthetic financial data,
a separate database identity, and a separate local port.

Backtesting does not persist or modify market observations.

## Verified Development Baseline

Local verification on December 14, 2026:

| Metric | Result |
|---|---:|
| Unit tests | 3,175 passed |
| PostgreSQL integration tests | 114 passed |
| Total automated tests | 3,289 passed |
| New backtesting-related unit tests | 1,106 |
| New backtesting integration tests | 16 |
| Overall code coverage | 95.37% |
| Required coverage | 90% |
| Financial records independently verified | 18,870 |
| Verified market assets | 15 |
| Database discrepancies | 0 |

## Limitations

QuantScope is a financial research and educational platform.

Historical results do not establish future investment performance.

The current implementation assumes aligned historical price observations,
long-only portfolios, fractional holdings, and a common monetary unit.

Adjusted closing prices are used as a total-return proxy by default.
Individual dividend cash flows and actual share transactions are not
reconstructed.

The transaction model does not explicitly simulate bid-ask spreads,
market impact, taxes, liquidity restrictions, or partial executions.

Portfolio weight constraints apply to allocation targets. Actual
holdings may drift between rebalancing events.

Historical asset selection may introduce survivorship and selection bias.
Benchmark comparisons exclude benchmark transaction costs.

Historical market data used for local research is not redistributed
with the source repository. Public deployment requires appropriate
market-data licensing.

The backtesting engine is not a brokerage execution system or
personalized investment advisory service.
