# Monte Carlo Simulation Engine

## Overview

QuantScope provides a modular Monte Carlo simulation engine for
evaluating hypothetical portfolio wealth distributions, financial risk,
and sensitivity to alternative market assumptions.

The engine integrates historical market data, portfolio allocation,
stochastic return generation, wealth compounding, probabilistic
statistics, and financial risk analysis through a unified service.

## Features

- Correlated multivariate Geometric Brownian Motion (GBM).
- Joint historical bootstrap return simulation.
- Constant-weight and buy-and-hold portfolio strategies.
- Equal-weight, custom-weight, minimum-variance, maximum-Sharpe,
  and target-return portfolio allocations.
- Configurable simulation horizons and initial capital.
- Reproducible PCG64 random number generation.
- Historical calibration using PostgreSQL market data.
- Batched simulation with computational resource limits.
- Terminal wealth and return distributions.
- Pointwise wealth percentile bands.
- Probability of loss, profit, break-even, and target achievement.
- Monte Carlo sampling standard errors.
- Simulated Value at Risk and Expected Shortfall.
- Path-dependent maximum drawdown analysis.
- Predefined and custom hypothetical market scenarios.
- Command-line interface and reusable Python service.

## Module Architecture

| Module | Responsibility |
|---|---|
| `config.py` | Simulation configuration and computational limits |
| `exceptions.py` | Domain-specific simulation exceptions |
| `validation.py` | Financial input and batch validation |
| `random.py` | Reproducible random number generation |
| `gbm.py` | Historical GBM parameter calibration |
| `multivariate.py` | Correlated stochastic return generation |
| `bootstrap.py` | Joint empirical return resampling |
| `portfolio.py` | Portfolio wealth compounding |
| `statistics.py` | Distributional statistics and percentile bands |
| `risk.py` | Terminal loss and drawdown risk analytics |
| `scenarios.py` | Hypothetical market parameter transformations |
| `service.py` | Unified simulation orchestration |

## Mathematical Methodology

### Geometric Brownian Motion

Historical adjusted prices are converted into periodic log returns.

For each asset:

    r(t) = log(P(t) / P(t-1))

The model estimates the historical mean log-return vector and sample
covariance matrix.

Annualized calibration parameters are calculated as:

    annual_log_mean = periodic_log_mean * periods_per_year

    annual_covariance = periodic_covariance * periods_per_year

    annual_volatility = sqrt(diagonal(annual_covariance))

    annual_GBM_drift = annual_log_mean + 0.5 * annual_variance

Correlated log returns are generated using:

    simulated_log_returns = mean + factor @ independent_normals

The covariance factor is constructed through symmetric eigenvalue
decomposition. This supports positive semidefinite covariance matrices,
including singular matrices and deterministic assets.

Small negative eigenvalues attributable to numerical rounding are
clipped to zero. Materially invalid covariance matrices are rejected.

Simulated log returns are converted into positive gross returns using:

    gross_return = exp(simulated_log_return)

### Historical Bootstrap

The empirical bootstrap model samples complete historical return
vectors uniformly with replacement.

Sampling complete rows preserves contemporaneous cross-asset
dependence in the empirical distribution.

The current implementation uses independent sampling across periods.
It does not preserve temporal autocorrelation or volatility clustering.

Nonbaseline bootstrap scenarios transform historical log returns
before resampling. Such observations represent hypothetical
transformations rather than unchanged historical returns.

## Portfolio Wealth

Both return models produce batches with dimensions:

    (simulation_paths, horizon, asset_count)

The portfolio engine converts these batches into wealth matrices:

    (simulation_paths, horizon + 1)

The first column always represents the initial portfolio capital.

### Constant Weight

Portfolio allocations are restored to their target weights before
each return period.

    V(t) = V(t-1) * sum(weight(i) * gross_return(i,t))

### Buy and Hold

Initial capital is allocated once and individual asset values evolve
without subsequent rebalancing.

    V(t) = V(0) * sum(weight(i) * cumulative_growth(i,t))

Both strategies assume fully invested, long-only allocations.

Transaction costs, taxes, slippage, liquidity constraints, and market
impact are excluded from the current simulation engine.

## Statistical Analytics

The statistics module calculates:

- Mean, median, minimum, and maximum terminal wealth.
- Mean and median terminal total return.
- Sample standard deviation of terminal wealth and returns.
- Monte Carlo standard errors.
- Mean portfolio wealth at each simulated period.
- Pointwise wealth percentile bands.
- Probability of terminal loss.
- Probability of terminal profit.
- Probability of break-even.
- Probability of achieving the configured target total return.

Default percentile levels:

    1, 5, 10, 25, 50, 75, 90, 95, 99

Percentile bands use linear empirical quantile interpolation.

The simulation target return applies to the complete simulated horizon,
rather than representing an annualized expected return.

Monte Carlo standard errors describe finite-sample uncertainty
conditional on the selected model and calibration parameters.
They do not quantify uncertainty about future markets.

## Financial Risk Analytics

### Simulated Value at Risk

Terminal losses are defined as the negative of terminal total returns.

Value at Risk is calculated using the empirical inverse-CDF loss
quantile at the configured confidence level.

### Expected Shortfall

Expected Shortfall represents the average loss in the upper loss tail.

Fractional observations at the tail boundary are included to avoid
arbitrary rounding of the effective tail sample size.

Both VaR and Expected Shortfall use signed losses. Negative values
are possible when the relevant loss quantile or tail represents gains.

Monetary risk values are calculated by multiplying the corresponding
return-based risk measure by initial capital.

### Maximum Drawdown

For every simulation path, the engine calculates the largest relative
decline from a previously reached wealth peak.

    running_peak(t) = max(V(0), ..., V(t))

    drawdown(t) = V(t) / running_peak(t) - 1

    maximum_drawdown = min(drawdown(t))

The initial capital observation is included when calculating
running peaks.

Maximum drawdowns are reported as signed negative values.
Drawdown at confidence is reported as a positive loss magnitude.

## Scenario Analysis

The scenario engine supports predefined and custom adjustments to
annualized log-return drift and return volatility.

| Scenario | Annual log-drift adjustment | Volatility multiplier |
|---|---:|---:|
| Baseline | 0% | 1.0 |
| Bull market | +10% | 0.9 |
| Bear market | -20% | 1.3 |
| High volatility | 0% | 1.5 |
| Severe stress | -35% | 2.0 |

For GBM, scenario transformations adjust the calibrated periodic
log-return mean and covariance.

    scenario_mean = historical_mean + annual_adjustment / frequency

    scenario_covariance = historical_covariance * multiplier^2

For historical bootstrap, empirical log returns are centered,
scaled, and shifted before conversion back to gross returns.

These transformations preserve the log-return correlation structure
when the volatility multiplier is positive and the relevant assets
have nonzero variance.

The predefined scenario parameters are hypothetical assumptions.
They are not market forecasts or statistically estimated crisis regimes.

## Default Configuration

| Parameter | Default |
|---|---:|
| Simulation method | GBM |
| Portfolio strategy | Constant weight |
| Simulation paths | 10,000 |
| Horizon | 252 periods |
| Periods per year | 252 |
| Initial capital | 100,000 |
| Confidence level | 95% |
| Target total return | 0% |
| Random seed | 42 |
| Requested batch size | 1,000 |
| Historical price field | Adjusted close |

## Computational Resource Management

The simulation engine generates asset returns in batches rather than
retaining all simulated asset returns simultaneously.

Only portfolio wealth paths are retained for downstream statistical
and risk calculations.

| Resource | Maximum |
|---|---:|
| Simulation paths | 100,000 |
| Horizon | 2,520 periods |
| Assets | 100 |
| Requested batch size | 10,000 |
| Retained wealth values | 5,000,000 |
| Total simulated asset return values | 100,000,000 |
| Asset return values per batch | 2,000,000 |

All applicable constraints must be satisfied simultaneously.

The effective batch size is automatically reduced when required
by the asset return workload limit.

For a 15-asset simulation with 10,000 paths and a 252-period horizon:

- Simulated asset observations: 37,800,000.
- Effective batch size: 529 paths.
- Completed batches: 19.
- Retained wealth matrix: 10,000 x 253.
- Retained wealth array memory: approximately 19.30 MiB.

Actual process memory is higher because calibration, return generation,
compounding, and statistical calculations require temporary arrays.

The current limits apply to individual simulation requests.
Additional aggregate concurrency controls will be required for a
public multi-user API.

## Python Usage

### Database-backed simulation

```python
from datetime import date

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.service import simulate_market_portfolio

config = SimulationConfig(
    method="gbm",
    num_simulations=10000,
    horizon=252,
    initial_capital=100000,
    target_return=0.10,
    seed=42,
)

result = simulate_market_portfolio(
    symbols=["AAPL", "MSFT", "SPY"],
    start=date(2020, 1, 1),
    end=date(2025, 1, 1),
    config=config,
)

print(result.statistics.mean_terminal_wealth)
print(result.statistics.probability_of_loss)
print(result.risk.value_at_risk)
print(result.risk.expected_shortfall)
```

### Optimized portfolio simulation

```python
from datetime import date

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.service import PortfolioConfig
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.service import simulate_market_portfolio

portfolio = PortfolioConfig(
    method="maximum_sharpe",
    constraints=PortfolioConstraints(max_weight=0.50),
    include_frontier=False,
)

result = simulate_market_portfolio(
    symbols=["AAPL", "MSFT", "SPY"],
    start=date(2020, 1, 1),
    end=date(2025, 1, 1),
    config=SimulationConfig(seed=42),
    portfolio_config=portfolio,
)

print(result.weights)
print(result.statistics.mean_terminal_wealth)
```

### Hypothetical stress testing

```python
from datetime import date

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.scenarios import get_predefined_scenario
from quantscope.simulation.service import simulate_market_portfolio

result = simulate_market_portfolio(
    symbols=["AAPL", "MSFT", "SPY"],
    start=date(2020, 1, 1),
    end=date(2025, 1, 1),
    config=SimulationConfig(method="historical_bootstrap"),
    scenario=get_predefined_scenario("severe_stress"),
)

print(result.statistics.probability_of_loss)
print(result.risk.expected_shortfall)
```

The service also accepts historical price DataFrames through
`simulate_portfolio()` without requiring a database connection.

Explicit custom weights and portfolio optimization configurations
are mutually exclusive.

Portfolio optimization targets represent annualized expected returns.
Simulation targets represent total returns over the simulated horizon.

## Command-Line Interface

Display all available parameters:

```bash
python scripts/run_simulation.py --help
```

Execute the default simulation:

```bash
python scripts/run_simulation.py
```

Execute an optimized portfolio simulation:

```bash
python scripts/run_simulation.py --allocation maximum_sharpe --max-weight 0.25
```

Execute a severe stress scenario:

```bash
python scripts/run_simulation.py --method historical_bootstrap --scenario severe_stress
```

Execute a custom portfolio simulation:

```bash
python scripts/run_simulation.py --symbols AAPL MSFT SPY --allocation custom_weight --weights AAPL=0.4 MSFT=0.3 SPY=0.3
```

Execute a custom hypothetical scenario:

```bash
python scripts/run_simulation.py --drift-adjustment -0.15 --volatility-multiplier 1.75
```

Request a new random seed:

```bash
python scripts/run_simulation.py --random-seed
```

The effective random seed is included in the output and can be
supplied through `--seed` to reproduce the experiment in the same
numerical environment.

## Result Structure

The unified simulation service returns a structured `SimulationResult`
containing:

| Attribute | Contents |
|---|---|
| `config` | Simulation configuration |
| `scenario` | Applied hypothetical scenario |
| `assets` | Ordered asset identifiers |
| `weights` | Portfolio allocations |
| `capital_allocations` | Initial capital distribution |
| `historical_start` | First historical observation |
| `historical_end` | Last historical observation |
| `effective_seed` | Actual random seed used |
| `effective_batch_size` | Computational batch size |
| `batch_count` | Completed batches |
| `wealth_paths` | Complete simulated portfolio wealth matrix |
| `statistics` | Distributional statistics and percentile bands |
| `risk` | Terminal loss and drawdown risk analytics |
| `portfolio_analysis` | Optional historical portfolio analysis |

## Testing and Verification

The Monte Carlo development phase introduced:

- 886 unit tests.
- 30 PostgreSQL integration tests.
- 916 simulation-specific tests in total.

At the Day 5 local verification checkpoint:

| Metric | Verified result |
|---|---:|
| Complete unit suite | 2,069 passing tests |
| Complete integration suite | 98 passing tests |
| Complete project suite | 2,167 passing tests |
| Project coverage | 96.60% |
| Required coverage | 90% |
| Local regression execution | 67.90 seconds |

Coverage applies to the instrumented QuantScope package and includes
branch coverage. It does not represent every external script.

The simulation-specific suite passed with warnings treated as errors.

Independent mathematical verification scripts are available:

```bash
python scripts/verify_simulation_calibration.py
python scripts/verify_simulation_multivariate.py
python scripts/verify_simulation_bootstrap.py
python scripts/verify_simulation_portfolio.py
python scripts/verify_simulation_risk.py
python scripts/verify_simulation_scenarios.py
python scripts/verify_simulation_service.py
```

These scripts verify calibration, covariance reconstruction, empirical
resampling, wealth compounding, risk measures, scenario sensitivity,
and end-to-end service consistency.

The real-data verification scripts require the project's original
locally ingested historical dataset.

## Local Verification Benchmarks

The development dataset contains 15 financial assets and 18,870
historical daily price records covering January 2020 through
December 2024.

| Verification workload | Local execution |
|---|---:|
| Correlated GBM generation and statistical verification | 1.3223 s |
| Historical bootstrap generation and verification | 1.5253 s |
| Portfolio wealth verification | 5.1131 s |
| Simulation statistics and risk verification | 5.6530 s |
| Scenario sensitivity verification | 14.7109 s |
| Unified simulation service verification | 11.2733 s |

The individual workloads perform different operations and should not
be interpreted as directly comparable generation benchmarks.

Execution times are local development measurements, not guaranteed
production performance or service-level commitments.

## Database Integrity

The simulation engine does not introduce new database migrations or
persist generated simulation paths.

Historical prices are retrieved from the existing PostgreSQL market
schema. Simulation calculations are performed in memory.

Integration tests use a separate disposable PostgreSQL test database
containing synthetic financial observations.

Following the complete Day 5 regression:

- All 15 development assets were verified.
- All 18,870 historical observations matched the original Parquet data.
- No numerical discrepancies were detected.
- Alembic remained at revision `0001`.
- No new migration operations were required.

## Assumptions and Limitations

- Historical calibration does not guarantee future market behavior.
- GBM assumes stationary parameters and normally distributed
  independent log-return increments across periods.
- Historical bootstrap does not preserve temporal dependence.
- Scenario transformations retain the original log-return dependence
  structure rather than introducing changing market correlations.
- Optimization and simulation may use the same calibration sample.
  Their combined results are not independent out-of-sample evidence.
- Transaction costs, taxes, slippage, and liquidity effects are omitted.
- Portfolios are fully invested and long-only.
- Historical observations are assumed to represent equally spaced
  return periods.
- Annualization frequency does not resample historical observations.
- Currency conversion is not performed.
- Percentile bands are pointwise distributions, not simultaneous
  confidence intervals or individual investment paths.
- Extreme tail estimates can be unreliable with insufficient
  simulation observations.
- Random reproducibility depends on the numerical environment,
  historical inputs, and simulation configuration.
- NumPy result arrays are marked read-only, but contained pandas
  objects are not deeply immutable.
- Additional API serialization and concurrent resource controls are
  required before public deployment.

QuantScope is a financial research and software engineering project.
Its simulation outputs are hypothetical analytical results and are
not guaranteed investment outcomes.