 # Portfolio Construction and Optimization

## Overview

QuantScope's portfolio intelligence engine provides constrained portfolio
construction, mean-variance optimization, historical performance analysis,
efficient frontier generation, and portfolio risk decomposition.

The portfolio layer builds upon the existing quantitative analytics engine
and PostgreSQL market data infrastructure.

All financial calculations are implemented independently of the presentation
layer, allowing the same functionality to be reused by command-line tools,
future API endpoints, and interactive visualizations.

## Implemented Capabilities

- Equal-weight portfolio construction.
- Custom-weight portfolio construction.
- Fully invested, long-only allocation constraints.
- Configurable minimum and maximum asset allocations.
- Monetary capital allocation.
- Historical arithmetic expected return estimation.
- Exponentially weighted expected return estimation.
- Constant-weight historical portfolio analysis.
- Buy-and-hold historical portfolio analysis.
- Portfolio performance and tail-risk measurements.
- Global minimum-variance optimization.
- Maximum-Sharpe optimization.
- Target-return optimization.
- Efficient frontier generation.
- Asset-level risk contribution analysis.
- Portfolio concentration and diversification measurements.
- Unified portfolio intelligence service.
- Configurable command-line interface.
- Unit and PostgreSQL integration testing.

## Architecture

```mermaid
flowchart TD
    A[PostgreSQL Market Data] --> B[Historical Price Matrix]
    B --> C[Quantitative Analytics Engine]
    C --> D[Asset Returns]
    D --> E[Expected Return Estimation]
    D --> F[Annualized Covariance Matrix]
    E --> G[Portfolio Construction and Optimization]
    F --> G
    H[Allocation Constraints] --> G
    G --> I[Portfolio Weights]
    I --> J[Historical Performance]
    I --> K[Risk Contributions]
    E --> L[Efficient Frontier]
    F --> L
    H --> L
    J --> M[Portfolio Intelligence Service]
    K --> M
    L --> M
    I --> M
    M --> N[Command-Line Interface]
    M -.-> O[Future FastAPI Backend]
    O -.-> P[Future React Dashboard]
```

## Module Structure

| Module | Responsibility |
|---|---|
| `exceptions.py` | Portfolio-specific exceptions |
| `validation.py` | Asset, weight, and numerical input validation |
| `constraints.py` | Allocation bounds and feasibility checks |
| `allocation.py` | Equal and custom weights, monetary allocation |
| `expected_returns.py` | Expected return estimation |
| `returns.py` | Portfolio returns and wealth calculations |
| `performance.py` | Historical portfolio performance and risk |
| `optimization.py` | Constrained numerical optimization |
| `frontier.py` | Efficient frontier generation |
| `risk_contribution.py` | Risk decomposition and concentration |
| `service.py` | Unified portfolio intelligence interface |

## Financial Methodology

### Portfolio Weights

A fully invested portfolio satisfies:

$$
\sum_{i=1}^{n} w_i = 1
$$

The initial implementation supports long-only portfolios:

$$
0 \leq w_i \leq 1
$$

Uniform lower and upper allocation boundaries can also be specified:

$$
w_{\min} \leq w_i \leq w_{\max}
$$

The allocation constraints are feasible when:

$$
n w_{\min} \leq 1 \leq n w_{\max}
$$

Invalid custom allocations are rejected rather than silently normalized.

### Equal-Weight Portfolios

Each asset receives an identical allocation:

$$
w_i = \frac{1}{n}
$$

For initial capital C, the monetary allocation to each asset is:

$$
C_i = C w_i
$$

### Expected Return Estimation

The historical arithmetic estimator uses the sample mean of periodic
simple returns multiplied by the annualization frequency.

$$
\hat{\mu}_i =
N \frac{1}{T}\sum_{t=1}^{T} r_{i,t}
$$

Where:

- N is the number of observations per year.
- T is the number of observed returns.
- r denotes the periodic simple return.

For daily financial data, the default annualization frequency is 252.

An exponentially weighted estimator is also available. It assigns greater
importance to recent observations using an adjustable span.

The default exponential span is 60 observations.

Expected return estimates are statistical inputs to portfolio optimization.
They are not guaranteed future investment returns.

Historical geometric annualized returns are calculated separately.

### Expected Portfolio Return

$$
E[R_p] = w^T \mu
$$

### Portfolio Covariance and Volatility

The annualized sample covariance matrix is:

$$
\Sigma_{\text{annual}} = N \Sigma_{\text{periodic}}
$$

Portfolio variance is:

$$
\sigma_p^2 = w^T \Sigma w
$$

Portfolio volatility is:

$$
\sigma_p = \sqrt{w^T \Sigma w}
$$

Covariance matrices are checked for matching asset labels, finite values,
symmetry, and positive semidefiniteness within numerical tolerances.

### Expected Sharpe Ratio

$$
S_p = \frac{w^T \mu - R_f}{\sigma_p}
$$

The optimization objective subtracts the configured annual risk-free
rate directly from annualized arithmetic expected returns.

Historical Sharpe calculations use periodic excess returns and a
compounded annual-to-periodic risk-free conversion.

Consequently, the expected and historical Sharpe ratios can differ,
particularly when the risk-free rate is nonzero.

## Portfolio Optimization

The optimization engine uses SciPy's Sequential Least Squares
Programming (SLSQP) algorithm.

Covariance matrices are scaled before optimization to improve numerical
conditioning.

Analytical objective gradients are supplied to the solver.

Returned weights and financial metrics are independently checked for
numerical validity and constraint compliance.

### Global Minimum Variance

The minimum-variance portfolio solves:

$$
\min_w w^T \Sigma w
$$

Subject to full investment and allocation constraints.

The objective minimizes estimated risk without imposing a required
expected return.

### Maximum Sharpe

The maximum-Sharpe portfolio maximizes:

$$
\frac{w^T \mu - R_f}{\sqrt{w^T \Sigma w}}
$$

For positive expected excess returns, the implementation transforms
the fractional optimization objective into a constrained quadratic
optimization problem.

The transformed solution is converted back into fully invested
portfolio weights.

The current implementation requires a sufficiently well-conditioned
positive definite covariance matrix for this optimization method.

When no feasible portfolio offers positive expected excess return,
the optimizer raises an explicit portfolio optimization exception.

### Target Return

The target-return optimizer minimizes portfolio variance subject
to an expected return equality constraint:

$$
w^T \mu = R_{\text{target}}
$$

The feasible expected return range is calculated before optimization.

Targets outside this range are rejected within the configured
numerical tolerance.

## Efficient Frontier

The efficient frontier represents minimum-variance portfolios across
a range of feasible expected returns.

By default, the generator constructs the upper efficient branch
starting at the global minimum-variance portfolio and ending at
the maximum feasible expected return.

The default number of requested frontier points is 50.

Supported point counts range from 2 to 500. Degenerate return
ranges can produce a single distinct frontier point.

The result contains:

- Target expected returns.
- Achieved expected returns.
- Portfolio variance.
- Portfolio volatility.
- Expected Sharpe ratios.
- Solver iteration counts.
- Individual asset allocations for each frontier point.

For the upper frontier, portfolio variance is checked for monotonicity
within numerical tolerance.

The frontier is a discrete numerical approximation, not an analytical
continuous curve.

## Historical Portfolio Strategies

### Constant Weight

Portfolio weights are restored to their specified allocation at
every return observation.

$$
r_{p,t} = \sum_{i=1}^{n}w_i r_{i,t}
$$

Historical wealth is calculated through compounding:

$$
V_t = V_0\prod_{k=1}^{t}(1+r_{p,k})
$$

Transaction costs are not included.

### Buy and Hold

Initial portfolio allocations are held without rebalancing.

$$
V_t =
V_0\sum_{i=1}^{n}w_i\frac{P_{i,t}}{P_{i,0}}
$$

Asset weights drift as relative asset prices change.

When adjusted closing prices are used, this represents total-return
exposure rather than literal fixed-share holdings with cash dividends.

## Portfolio Performance

The performance engine reuses the quantitative analytics layer.

Available measurements include:

- Total historical return.
- Geometric annualized return.
- Arithmetic annualized return.
- Periodic volatility.
- Annualized volatility.
- Annualized downside deviation.
- Sharpe ratio.
- Sortino ratio.
- Maximum drawdown.
- Current drawdown.
- Maximum drawdown duration.
- Historical Value at Risk.
- Historical Expected Shortfall.
- Parametric Value at Risk.
- Parametric Expected Shortfall.
- Final historical wealth.

The initial capital is included in the wealth series before drawdown
calculation so that first-period losses are correctly represented.

Undefined risk-adjusted ratios are represented as missing values
when the required risk denominator is zero.

Tail-risk measurements describe the original return observation
frequency unless explicitly transformed elsewhere.

Drawdown duration is measured in observations rather than calendar days.

## Risk Contribution Analysis

Marginal contribution to portfolio volatility:

$$
MRC_i = \frac{(\Sigma w)_i}{\sigma_p}
$$

Component contribution:

$$
CRC_i = w_i MRC_i
$$

Percentage contribution:

$$
PCR_i = \frac{CRC_i}{\sigma_p}
$$

Component contributions reconcile with total portfolio volatility:

$$
\sum_i CRC_i = \sigma_p
$$

Percentage contributions sum to one when portfolio volatility
is positive.

Negative asset risk contributions are permitted because an asset
can reduce aggregate portfolio risk through covariance effects.

When portfolio volatility is zero, marginal, component, and
percentage volatility contributions are undefined.

## Diversification and Concentration

### Diversification Ratio

$$
DR = \frac{\sum_i w_i \sigma_i}{\sigma_p}
$$

### Herfindahl Concentration Index

$$
HHI = \sum_i w_i^2
$$

### Effective Asset Count

$$
N_{\text{effective}} = \frac{1}{HHI}
$$

Effective asset count describes allocation concentration, not
the number of statistically independent investments.

Risk decomposition is evaluated using the specified initial
portfolio weights and estimated covariance matrix.

For buy-and-hold portfolios, it does not represent the evolving
risk exposure throughout the holding period.

## Unified Portfolio Service

The application-level service is implemented in:

`src/quantscope/portfolio/service.py`

It exposes two primary entry points:

- `analyze_portfolio()`
- `analyze_market_portfolio()`

The first accepts an existing historical price matrix.

The second retrieves historical prices from PostgreSQL before
executing the same portfolio analysis workflow.

### Python Example

```python
from datetime import date

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_market_portfolio,
)

config = PortfolioConfig(
    method="maximum_sharpe",
    initial_capital=100000.0,
    constraints=PortfolioConstraints(max_weight=0.25),
    frontier_points=50,
)

result = analyze_market_portfolio(
    symbols=["AAPL", "MSFT", "SPY", "GLD", "TLT"],
    start=date(2020, 1, 1),
    end=date(2025, 1, 1),
    config=config,
)

print(result.weights)
print(result.expected_portfolio_return)
print(result.expected_portfolio_volatility)
print(result.asset_summary)
print(result.frontier.points)
```

### Supported Construction Methods

| Method | Description |
|---|---|
| `equal_weight` | Uniform asset allocation |
| `custom_weight` | Explicit user-specified weights |
| `minimum_variance` | Minimize estimated portfolio variance |
| `maximum_sharpe` | Maximize expected risk-adjusted return |
| `target_return` | Minimize variance at a specified return |

### Structured Results

The service returns a structured `PortfolioAnalysisResult` containing:

- Historical prices and asset returns.
- Expected asset returns.
- Annualized covariance matrix.
- Portfolio weights and capital allocations.
- Expected portfolio return, volatility, and Sharpe ratio.
- Feasible expected return boundaries.
- Historical performance results.
- Risk contribution results.
- Optional optimization results.
- Optional efficient frontier results.
- Asset-level portfolio summary.

These results are designed for future API serialization and
interactive dashboard integration.

## Command-Line Interface

Run the default portfolio analysis:

```powershell
python scripts/run_portfolio.py
```

### Minimum-Variance Portfolio

```powershell
python scripts/run_portfolio.py --method minimum_variance --max-weight 0.25
```

### Maximum-Sharpe Portfolio

```powershell
python scripts/run_portfolio.py --method maximum_sharpe --max-weight 0.25 --initial-capital 100000
```

### Target-Return Portfolio

```powershell
python scripts/run_portfolio.py --method target_return --target-return 0.20 --max-weight 0.25
```

### Custom-Weight Portfolio

```powershell
python scripts/run_portfolio.py --symbols AAPL MSFT SPY GLD TLT --method custom_weight --weights AAPL=0.25 MSFT=0.25 SPY=0.20 GLD=0.20 TLT=0.10 --strategy buy_and_hold --no-frontier
```

### Exponential Expected Return Estimation

```powershell
python scripts/run_portfolio.py --expected-return-method exponential --exponential-span 60
```

### Available Arguments

| Argument | Default |
|---|---|
| `--symbols` | All supported assets |
| `--start` | 2020-01-01 |
| `--end` | 2025-01-01, exclusive |
| `--method` | equal_weight |
| `--strategy` | constant_weight |
| `--weights` | None |
| `--initial-capital` | 10000 |
| `--periods-per-year` | 252 |
| `--risk-free-rate` | 0.0 |
| `--confidence-level` | 0.95 |
| `--min-weight` | 0.0 |
| `--max-weight` | 1.0 |
| `--target-return` | None |
| `--expected-return-method` | historical_mean |
| `--exponential-span` | 60 |
| `--frontier-points` | 50 |
| `--no-frontier` | Disabled by default |
| `--price-field` | adjusted_close |

Rates and portfolio weights are expressed as decimal values.

For example, 25% is represented as 0.25.

## Mathematical Verification

The portfolio layer was verified through analytical reference
solutions, synthetic financial datasets, numerical edge cases,
and historical PostgreSQL market data.

Dedicated verification scripts:

```powershell
python scripts/verify_portfolio_returns.py
python scripts/verify_portfolio_performance.py
python scripts/verify_portfolio_optimization.py
python scripts/verify_portfolio_frontier.py
```

Verification includes:

- Weight and capital allocation reconciliation.
- Independent expected return calculations.
- Independent covariance and volatility calculations.
- Historical wealth reconstruction.
- Constraint feasibility checks.
- Analytical optimization reference solutions.
- Reproducible random portfolio comparisons.
- Efficient frontier monotonicity.
- Target-return achievement.
- Risk contribution reconciliation.
- Numerical overflow handling.
- Invalid solver result rejection.
- Degenerate covariance handling.

Random reference portfolios provide an additional numerical
sanity check but do not constitute a formal proof of global optimality.

## Local Development Benchmark

The portfolio implementation was evaluated using 15 assets and
18,870 historical daily price records.

The historical dataset contains 1,258 aligned price observations
and 1,257 return observations per asset.

The verification environment used Python 3.12 and PostgreSQL 17.

| Operation | Measured time |
|---|---:|
| Portfolio return calculations | 0.1027 seconds |
| Two historical performance analyses | 0.0250 seconds |
| Three constrained portfolio optimizations | 0.0409 seconds |
| 50-point efficient frontier generation | 0.3337 seconds |
| Full default portfolio CLI | 1.1513 seconds |
| Maximum-Sharpe portfolio CLI | 0.8659 seconds |
| Custom buy-and-hold portfolio CLI | 0.5291 seconds |
| Target-return portfolio CLI | 0.7624 seconds |

These are individual local development measurements rather than
formal production performance guarantees.

## Automated Testing

At the completion of the portfolio development phase:

| Metric | Result |
|---|---:|
| New portfolio unit tests | 498 |
| New PostgreSQL integration tests | 18 |
| Total unit tests | 1183 |
| Total integration tests | 68 |
| Total passing tests | 1251 |
| Combined code coverage | 97.47% |
| Coverage requirement | 90% |

Execute the unit test suite:

```powershell
python -m pytest tests/unit -q
```

Execute the complete suite after configuring the isolated PostgreSQL
integration environment according to the main project README:

```powershell
python -m pytest tests/unit tests/integration --cov=quantscope --cov-report=term-missing --cov-fail-under=90
```

Code quality verification:

```powershell
ruff check src tests scripts migrations
ruff format --check src tests scripts migrations
python -m pip check
```

## Database Integration

The portfolio engine retrieves historical observations from
the existing market database schema.

Portfolio analysis is performed on demand.

No additional database tables or schema migrations are required
for the current implementation.

The development database was independently verified against the
original local Parquet datasets after automated integration testing.

All 18,870 observations across 15 supported assets matched exactly
for the verified historical period.

## Limitations

The current implementation is intended for quantitative research
and educational portfolio analysis.

Known limitations include:

- Historical expected returns are uncertain statistical estimates.
- Sample covariance estimates may be sensitive to the selected period.
- Optimized historical performance is in-sample.
- No out-of-sample strategy profitability has been established.
- Transaction costs, taxes, and market impact are excluded.
- Short selling, leverage, and cash allocations are not supported.
- Allocation bounds are uniform across assets.
- Portfolio allocations are not executed brokerage orders.
- Currency conversion is not modeled.
- Covariance regularization is not yet implemented.
- Maximum-Sharpe optimization rejects certain singular or poorly
  conditioned covariance matrices.
- Degenerate frontier cases may require additional dominance filtering.
- Extreme compounding and near-degenerate optimization inputs require
  further numerical hardening.
- Frozen result dataclasses do not make contained pandas objects immutable.
- Some defensive numerical error branches remain untested.
- Production API serialization and resource limits are not yet implemented.
- Market data redistribution rights must be established before deployment.

Future backtesting will introduce chronological estimation windows,
realistic rebalancing schedules, and explicit controls against
look-ahead bias.

## Next Development Phase

The next planned development phase is Monte Carlo simulation.

It will build upon the portfolio engine to introduce:

- Reproducible stochastic simulations.
- Multivariate correlated return generation.
- Historical bootstrap simulation.
- Portfolio wealth distributions.
- Probabilistic risk measurements.
- Scenario and sensitivity analysis.

## Related Documentation

- [Project architecture](architecture.md)
- [Quantitative financial analytics](analytics.md)
- [Main project README](../README.md)

## Disclaimer

QuantScope is an educational quantitative financial research project.
Its historical calculations, statistical estimates, and optimization
results are not personalized investment recommendations or guarantees
of future performance.
