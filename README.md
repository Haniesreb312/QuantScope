# QuantScope

### Quantitative Financial Analytics & Portfolio Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Tests](https://img.shields.io/badge/tests-2167%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-96.60%25-brightgreen)
![CI](https://github.com/Haniesreb312/QuantScope/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/status-active%20development-orange)

## Overview

QuantScope is an end-to-end quantitative financial analytics platform designed to support financial market research, portfolio analysis, statistical risk modelling, portfolio optimization, and investment strategy evaluation.

The project combines financial mathematics, data engineering, statistical modelling, and software engineering within a modular and testable architecture.

The long-term objective is to provide an interactive financial research platform integrating historical market analytics, portfolio optimization, Monte Carlo simulation, strategy backtesting, machine learning, and full-stack application development.

## Development Status

QuantScope is currently in active development.

The financial data engineering, PostgreSQL database, quantitative financial analytics, portfolio intelligence, and Monte Carlo simulation layers have been implemented and tested using five years of historical market data across 15 financial assets.

The quantitative analytics engine calculates 16 financial metrics per asset and generates 11 analytical DataFrames.

The portfolio intelligence engine provides constrained portfolio optimization, historical portfolio performance analysis, efficient frontier generation, risk contribution analysis, and diversification measurements.

The Monte Carlo engine supports correlated GBM, joint historical bootstrap, portfolio wealth projections, probabilistic risk analytics, and hypothetical scenario analysis.

All three analytical engines expose reusable application-level services and configurable command-line interfaces.

### Current Engineering Statistics

| Metric | Result |
|---|---:|
| Supported financial assets | 15 |
| Historical market observations | 18,870 |
| Historical analysis period | 2020-2024 |
| Unit tests | 2,069 passed |
| PostgreSQL integration tests | 98 passed |
| Total automated tests | 2,167 passed |
| Combined code coverage | 96.60% |
| Minimum CI coverage requirement | 90% |
| Portfolio construction methods | 5 |
| Historical portfolio strategies | 2 |
| Expected return estimation methods | 2 |
| Default efficient frontier points | 50 |
| Simulation models | 2 |
| Simulation-specific tests | 916 passed |
| Predefined simulation scenarios | 5 |
| Default Monte Carlo paths | 10,000 |
| Database numerical discrepancies | 0 |

## Implemented Features

### Financial Data Engineering

- Modular financial data provider architecture
- Historical market data ingestion
- Automated provider retry mechanism
- Financial data normalization
- OHLC and corporate action validation
- Exchange-local trading date preservation
- Atomic Parquet file persistence
- Strict serialization integrity verification
- Centralized configuration
- Structured application logging

### Database Engineering

- Containerized PostgreSQL 17 infrastructure
- SQLAlchemy relational database models
- Version-controlled Alembic migrations
- Separate market, portfolio, and analytics schemas
- Database connection pooling and health checks
- Transactional session management
- Financial asset registry
- Historical market data batch loading
- Conditional PostgreSQL upserts
- Idempotent historical data processing
- Primary key and foreign key enforcement
- Financial data integrity constraints
- Independent database-to-Parquet verification
- Isolated PostgreSQL integration testing

### Quantitative Financial Analytics

- Historical PostgreSQL market data retrieval
- Multi-asset historical price alignment
- Configurable adjusted and unadjusted closing prices
- Financial input validation
- Domain-specific analytics exceptions
- Simple and logarithmic returns
- Cumulative and total returns
- Historical investment wealth calculations
- Geometric annualized returns
- Arithmetic annualized returns
- Effective annual risk-free rate conversion
- Daily and annualized volatility
- Downside deviation
- Sharpe ratio
- Sortino ratio

### Financial Risk Analytics

- Historical running price peaks
- Historical drawdown series
- Maximum drawdown
- Current drawdown
- Drawdown duration
- Maximum drawdown duration
- Historical Value at Risk (VaR)
- Parametric Value at Risk
- Historical Expected Shortfall (ES)
- Parametric Expected Shortfall
- Configurable tail risk confidence levels
- Fractionally weighted empirical tail risk estimation

### Financial Dependence and Portfolio Risk

- Sample covariance matrices
- Annualized covariance matrices
- Pearson correlation matrices
- Spearman rank correlation matrices
- Rolling Pearson correlations
- Asset-label-aligned portfolio weights
- Covariance symmetry validation
- Positive semidefinite covariance validation
- Portfolio variance calculations
- Portfolio volatility calculations
- Historical diversification analysis

### Portfolio Construction

- Equal-weight portfolio construction
- Custom-weight portfolio construction
- Fully invested portfolio validation
- Long-only allocation constraints
- Configurable minimum asset allocations
- Configurable maximum asset allocations
- Allocation constraint feasibility checks
- Monetary capital allocation
- Asset-label-based weight alignment
- Explicit rejection of invalid allocation totals

### Expected Return Estimation

- Historical arithmetic mean estimation
- Exponentially weighted expected returns
- Configurable exponential observation span
- Configurable annualization frequency
- Expected portfolio return calculations
- Expected excess return calculations
- Explicit distinction between expected arithmetic returns and realized geometric returns

### Historical Portfolio Performance

- Constant-weight historical portfolio returns
- Buy-and-hold historical portfolio returns
- Portfolio cumulative returns
- Compounded portfolio wealth
- Historical allocation drift
- Historical portfolio volatility
- Portfolio-level Sharpe and Sortino ratios
- Portfolio drawdown analysis
- Historical and parametric portfolio tail risk
- Initial capital preservation in wealth series
- Undefined risk-adjusted ratio handling

### Numerical Portfolio Optimization

- Modern Portfolio Theory implementation
- Global minimum-variance optimization
- Maximum-Sharpe optimization
- Target-return optimization
- SciPy SLSQP numerical solver
- Analytical objective gradients
- Covariance scaling
- Positive-excess-return quadratic transformation
- Feasible expected return range calculations
- Numerical solver output validation
- Allocation constraint enforcement
- Independent financial metric reconciliation
- Analytical reference solution testing
- Reproducible random portfolio comparisons

### Efficient Frontier Generation

- Configurable efficient frontier point counts
- Upper efficient frontier generation
- Full minimum-variance frontier generation
- Feasible expected return boundary calculations
- Portfolio allocations for each frontier point
- Expected return and volatility calculations
- Expected Sharpe ratio calculations
- Solver iteration tracking
- Frontier variance monotonicity validation
- Degenerate return range handling
- Structured frontier DataFrames for future visualization

### Portfolio Risk Intelligence

- Marginal contribution to portfolio volatility
- Component contribution to portfolio volatility
- Percentage risk contribution
- Individual asset variance contribution
- Asset volatility measurements
- Diversification ratio
- Herfindahl concentration index
- Effective asset count
- Largest asset allocation measurement
- Negative risk contribution support
- Zero-volatility portfolio handling
- Independent risk contribution reconciliation

### Unified Analytics Service

- Database-independent numerical calculation functions
- Structured analytics configuration
- Reusable historical analytics service
- Configurable historical analysis periods
- Configurable annualization frequency
- Configurable annual risk-free rate
- Configurable confidence levels
- Configurable initial investment
- Structured financial summary tables
- Eleven analytical DataFrames
- Command-line financial analysis interface

### Unified Portfolio Intelligence Service

- Structured portfolio configuration
- Five portfolio construction methods
- Two historical portfolio strategies
- Two expected return estimation methods
- Configurable financial assumptions
- Configurable allocation constraints
- Optional efficient frontier generation
- Historical PostgreSQL integration
- Structured portfolio performance results
- Asset-level allocation and risk summaries
- Reusable portfolio analysis interface
- Configurable portfolio command-line interface
- Foundation for future FastAPI integration

### Monte Carlo Simulation Engine

- Historical GBM calibration and positive semidefinite covariance factorization
- Correlated multivariate log-return generation
- Joint historical bootstrap sampling
- Reproducible PCG64 random generation and effective seed replay
- Constant-weight and buy-and-hold wealth paths
- Integration with five portfolio allocation methods
- Batched return generation and per-request resource limits
- Terminal wealth and return distributions
- Pointwise wealth percentile bands and mean wealth paths
- Probability of loss, profit, break-even, and target achievement
- Monte Carlo sampling standard errors
- Empirical terminal VaR and fractionally weighted Expected Shortfall
- Path-dependent maximum drawdown analytics
- Five predefined and custom hypothetical market scenarios
- Database-independent and PostgreSQL-backed simulation services
- Configurable Monte Carlo command-line interface
- Automated CLI, numerical edge-case, and PostgreSQL integration tests

### Quality Assurance

- Automated unit and integration tests
- Synthetic financial test fixtures
- Mocked external provider tests
- Actual PostgreSQL transaction rollback tests
- Financial constraint enforcement tests
- Revised-price update verification
- Independent mathematical verification
- Financial numerical edge-case testing
- Floating-point overflow detection
- Invalid covariance matrix rejection
- Singular covariance testing
- Invalid solver output rejection
- Portfolio constraint reconciliation
- Repeatability and deterministic result testing
- Cross-platform continuous integration configuration
- Automated linting and formatting checks
- Minimum 90% code coverage requirement

## Engineering Benchmarks

The following benchmarks represent observed local development results from December 5-9, 2026.

Execution times are local measurements and should not be interpreted as production performance guarantees.

### Financial Data Ingestion

| Metric | Result |
|---|---:|
| Supported assets | 15 |
| Historical period | 2020-2024 |
| Daily records per asset | 1,258 |
| Total historical records | 18,870 |
| Successful ingestion rate | 100% |
| Pipeline execution time | 4.67 seconds |
| Parquet storage size | 0.9858 MiB |

### PostgreSQL Database

| Metric | Result |
|---|---:|
| Registered assets | 15 |
| Historical observations | 18,870 |
| Unique represented trading sessions | 1,258 |
| Application database schemas | 3 |
| Financial tables | 2 |
| CHECK constraints | 14 |
| Database indexes | 4 |
| Duplicate observations | 0 |
| Orphaned records | 0 |
| Incomplete cross-asset sessions | 0 |
| Exact numerical discrepancies | 0 |
| Daily price table storage | 3,040 KiB |
| Total database storage | Approximately 11 MiB |

### Transactional Loading Benchmark

The first full loading execution followed an initial three-asset loading experiment.

| Metric | First full load | Repeated load |
|---|---:|---:|
| Processed observations | 18,870 | 18,870 |
| Inserted or updated | 15,096 | 0 |
| Unchanged observations | 3,774 | 18,870 |
| Final database records | 18,870 | 18,870 |
| Execution time | 7.53 s | 6.19 s |

Repeated loading produces no duplicate records or unnecessary updates to unchanged observations.

### Quantitative Analytics Benchmark

Full historical analysis of the supported 15-asset universe.

| Metric | Result |
|---|---:|
| Analyzed assets | 15 |
| Historical price records | 18,870 |
| Return observations per asset | 1,257 |
| Total simple return values | 18,855 |
| Financial metrics per asset | 16 |
| Financial summary values | 240 |
| Generated analytical DataFrames | 11 |
| Covariance matrix dimensions | 15 x 15 |
| Correlation matrix dimensions | 15 x 15 |
| Unique asset pairs | 105 |
| Database retrieval and calculations | 0.6358 seconds |
| Complete CLI execution | 0.6565 seconds |

### Historical Financial Performance Example

The following results were calculated from adjusted closing prices between January 2, 2020, and December 31, 2024.

The annual risk-free rate is assumed to be zero, and annualization uses 252 trading observations per year.

| Asset | Annualized Return | Annualized Volatility | Sharpe Ratio | Maximum Drawdown |
|---|---:|---:|---:|---:|
| NVDA | 86.65% | 53.88% | 1.4265 | -66.34% |
| AAPL | 28.11% | 31.68% | 0.9404 | -31.43% |
| MSFT | 22.43% | 30.50% | 0.8162 | -37.15% |
| QQQ | 19.57% | 25.65% | 0.8257 | -35.12% |
| SPY | 14.28% | 21.00% | 0.7412 | -33.72% |
| GLD | 10.99% | 15.53% | 0.7493 | -22.00% |
| TLT | -6.26% | 17.96% | -0.2704 | -48.35% |

These results are historical analytical observations and should not be interpreted as forecasts or investment recommendations.

### Historical Tail Risk Example

Daily historical Value at Risk and Expected Shortfall at a 95% confidence level.

| Asset | Historical VaR | Historical Expected Shortfall |
|---|---:|---:|
| NVDA | 5.12% | 6.95% |
| META | 4.04% | 6.16% |
| AAPL | 3.05% | 4.44% |
| MSFT | 2.91% | 4.31% |
| SPY | 1.95% | 3.20% |
| TLT | 1.73% | 2.38% |
| GLD | 1.59% | 2.28% |

Positive tail risk values represent estimated losses.

VaR and Expected Shortfall are statistical estimates rather than guarantees of maximum future losses.

### Portfolio Diversification Benchmark

An equal-weight portfolio containing all 15 supported assets was evaluated using the historical annualized covariance matrix.

| Metric | Result |
|---|---:|
| Portfolio assets | 15 |
| Allocation per asset | 6.6667% |
| Total portfolio allocation | 100% |
| Annualized portfolio variance | 0.04472415 |
| Weighted individual asset volatility | 30.4396% |
| Annualized portfolio volatility | 21.1481% |
| Volatility reduction | 9.2915 percentage points |
| Unique asset correlation pairs | 105 |

Portfolio volatility was independently verified using the standard deviation of the corresponding weighted return series.

The calculation assumes constant portfolio weights at each return observation and excludes transaction costs.

It is not a buy-and-hold portfolio or a complete investment strategy backtest.

### Historical Portfolio Strategy Comparison

Two portfolio strategies were evaluated using identical initial equal-weight allocations across all 15 supported assets.

Both strategies use historical adjusted prices from 2020 through 2024 and an initial capital of $100,000.

| Metric | Constant Weight | Buy and Hold |
|---|---:|---:|
| Initial capital | $100,000 | $100,000 |
| Final historical wealth | $271,458.00 | $350,442.81 |
| Total return | 171.46% | 250.44% |
| Geometric annualized return | 22.17% | 28.58% |
| Annualized volatility | 21.15% | 24.65% |
| Historical Sharpe ratio | 1.0531 | 1.1438 |
| Historical Sortino ratio | 1.5007 | 1.6598 |
| Maximum drawdown | -28.37% | -32.84% |
| Maximum drawdown duration | 365 | 390 |
| Daily historical VaR | 1.95% | 2.43% |
| Daily historical Expected Shortfall | 3.16% | 3.53% |
| Largest final allocation | 6.67% | 42.77% |

The constant-weight strategy restores initial allocations at every return observation.

The buy-and-hold strategy permits asset weights to drift according to their relative historical performance.

The observed differences demonstrate the relationship between historical performance, concentration, and risk exposure.

These experiments exclude transaction costs, taxes, and market impact.

### Portfolio Optimization Benchmark

The portfolio optimization engine was evaluated using:

- All 15 supported financial assets.
- Historical observations from 2020 through 2024.
- Historical arithmetic expected return estimation.
- Annualized sample covariance.
- A zero annual risk-free rate.
- Long-only, fully invested portfolios.
- A maximum individual asset allocation of 25%.

| Portfolio | Expected Return | Annualized Volatility | Expected Sharpe |
|---|---:|---:|---:|
| Equal weight | 22.2702% | 21.1481% | 1.0531 |
| Minimum variance | 6.9976% | 10.8014% | 0.6478 |
| Maximum Sharpe | 30.8574% | 20.9775% | 1.4710 |
| Target return | 23.9177% | 16.8314% | 1.4210 |

The minimum-variance portfolio reduced estimated volatility by approximately 48.92% relative to the equal-weight portfolio.

The maximum-Sharpe portfolio improved the estimated Sharpe ratio by approximately 39.69% relative to the equal-weight portfolio.

These improvements refer only to the fitted historical estimation problem.

A reproducible random portfolio experiment generated 20,000 reference allocations, of which 14,747 satisfied the specified maximum allocation constraint.

The optimized portfolios outperformed the feasible random reference portfolios on their respective optimization objectives.

Random portfolio comparisons provide a useful numerical sanity check but do not constitute a formal proof of global optimality.

### Efficient Frontier Benchmark

| Metric | Result |
|---|---:|
| Supported assets | 15 |
| Requested frontier points | 50 |
| Generated frontier points | 50 |
| Portfolio allocation matrix | 50 x 15 |
| Minimum feasible expected return | 5.5296% |
| Maximum feasible expected return | 40.8378% |
| Global minimum-variance return | 6.9976% |
| Global minimum volatility | 10.8014% |
| Best sampled frontier Sharpe | 1.470901 |
| Direct maximum-Sharpe result | 1.470975 |
| Frontier generation time | 0.3337 seconds |
| Mathematical verification checks | 25/25 passed |

The small difference between the direct maximum-Sharpe solution and the best sampled frontier portfolio results from discrete frontier sampling.

### Portfolio Risk Contribution Benchmark

| Metric | Equal Weight | Minimum Variance | Maximum Sharpe |
|---|---:|---:|---:|
| Annualized volatility | 21.15% | 10.80% | 20.98% |
| Diversification ratio | 1.4394 | 1.8045 | 1.5201 |
| Concentration index | 0.0667 | 0.2214 | 0.1806 |
| Effective asset count | 15.00 | 4.52 | 5.54 |
| Largest allocation | 6.67% | 25.00% | 25.00% |

Capital allocation and portfolio risk contribution are not equivalent.

An asset can contribute disproportionately to portfolio risk depending on its volatility and covariance with other assets.

The effective asset count measures allocation concentration rather than statistical independence.

### Portfolio Engine Execution Benchmarks

| Operation | Measured Time |
|---|---:|
| Portfolio return calculations | 0.1027 seconds |
| Two historical performance analyses | 0.0250 seconds |
| Three constrained portfolio optimizations | 0.0409 seconds |
| 50-point efficient frontier generation | 0.3337 seconds |
| Default portfolio CLI execution | 1.1513 seconds |
| Maximum-Sharpe portfolio CLI execution | 0.8659 seconds |
| Custom buy-and-hold portfolio CLI execution | 0.5291 seconds |
| Target-return portfolio CLI execution | 0.7624 seconds |

The benchmark configurations differ in asset count, frontier settings, and financial assumptions.

These measurements should not be treated as directly comparable production latency benchmarks.

### Monte Carlo Simulation Benchmark

The default experiment uses 15 assets, historical adjusted prices from 2020 through 2024, 10,000 simulated paths, 252 return periods, equal weights, initial capital of 100,000, and seed 42.

| Metric | Result |
|---|---:|
| Simulated asset observations | 37,800,000 |
| Effective batch size | 529 |
| Completed batches | 19 |
| Retained portfolio wealth dimensions | 10,000 x 253 |
| Retained wealth array memory | 19.30 MiB |
| GBM generation and statistical verification | 1.3223 s |
| Bootstrap generation and statistical verification | 1.5253 s |
| Portfolio wealth verification | 5.1131 s |
| Statistics and risk verification | 5.6530 s |
| Scenario sensitivity verification | 14.7109 s |
| Unified simulation service verification | 11.2733 s |

These workloads include different verification operations and are not directly comparable pure generation benchmarks. Retained array memory excludes temporary arrays and other process memory.

### Hypothetical Portfolio Risk Example

The following local experiments use the same historical calibration period, equal-weight allocations, constant-weight rebalancing, 10,000 paths, 252 periods, and 95% risk confidence.

| Metric | GBM Baseline | Bootstrap Baseline | Bootstrap Severe Stress |
|---|---:|---:|---:|
| Mean terminal wealth | 125,422.22 | 125,253.21 | 102,987.81 |
| Median terminal wealth | 122,682.78 | 122,970.69 | 95,098.37 |
| Probability of loss | 17.30% | 16.61% | 55.02% |
| 95% terminal VaR | 14.09% | 13.47% | 52.83% |
| 95% terminal Expected Shortfall | 21.13% | 20.68% | 60.13% |

Severe stress assumes a -35 percentage-point annual log-return mean adjustment and a 2.0x volatility multiplier. These results are hypothetical model outputs, not forecasts or independent out-of-sample evidence.

### Automated Testing

Local verification on December 9, 2026.

| Metric | Result |
|---|---:|
| Foundation and database unit tests | 144 passed |
| Quantitative analytics unit tests | 541 passed |
| Portfolio unit tests | 498 passed |
| Simulation unit tests | 886 passed |
| Total unit tests | 2,069 passed |
| Database and loader integration tests | 32 passed |
| Analytics integration tests | 18 passed |
| Portfolio integration tests | 18 passed |
| Simulation integration tests | 30 passed |
| Total PostgreSQL integration tests | 98 passed |
| Total automated tests | 2,167 passed |
| Combined statement and branch coverage | 96.60% |
| Complete test execution time | 67.90 seconds |
| Python files compliant with formatting | 138 |
| Numerical values verified | 150,960 |
| Numerical discrepancies | 0 |
| Database integrity verification time | 6.37 seconds |

### Development Progress

| Development Phase | Unit Tests | Integration Tests | Total Tests |
|---|---:|---:|---:|
| Foundation and ingestion | 68 | 0 | 68 |
| Database engineering | 144 | 32 | 176 |
| Quantitative analytics | 685 | 50 | 735 |
| Portfolio intelligence | 1,183 | 68 | 1,251 |
| Monte Carlo simulation | 2,069 | 98 | 2,167 |

All benchmarks represent local development results.

Execution times depend on hardware, network conditions, provider availability, database state, and caching.

Historical financial examples are research outputs. Market data publication and redistribution rights must be reviewed before public distribution or deployment.

## Architecture

```mermaid
flowchart TD
    A[Financial Data Sources] --> B[Provider Interface]
    B --> C[Historical Data Ingestion]
    C --> D[Normalization and Validation]
    D --> E[Parquet Storage]
    E --> F[Transactional Database Loader]
    F --> G[PostgreSQL]

    E --> H[Independent Integrity Verification]
    G --> H

    G --> I[Historical Market Data Retrieval]
    I --> J[Financial Analytics Validation]
    J --> K[Aligned Historical Price Matrix]

    K --> L[Returns Engine]
    K --> M[Drawdown Engine]

    L --> N[Performance Engine]
    L --> O[Risk Engine]
    L --> P[Tail Risk Engine]
    L --> Q[Dependence Engine]

    K --> R[Unified Analytics Service]
    L --> R
    M --> R
    N --> R
    O --> R
    P --> R
    Q --> R

    R --> S[Structured Analytics Results]
    S --> T[Analytics CLI]

    K --> U[Portfolio Intelligence Service]
    L --> U
    Q --> U

    U --> V[Expected Return Estimation]
    U --> W[Portfolio Construction]
    U --> X[Allocation Constraints]

    V --> Y[Portfolio Optimization]
    W --> Y
    X --> Y

    Y --> AA[Historical Portfolio Performance]
    Y --> AB[Efficient Frontier]
    Y --> AC[Risk Contributions]

    AA --> AD[Structured Portfolio Results]
    AB --> AD
    AC --> AD

    AD --> AE[Portfolio CLI]

    K --> AF[Monte Carlo Simulation Service]
    AD --> AF
    AF --> AK[GBM or Historical Bootstrap]
    AK --> AL[Scenario Transformation]
    AL --> AM[Batched Return Generation]
    AM --> AN[Portfolio Wealth Paths]
    AN --> AO[Simulation Statistics and Risk]
    AO --> AP[Structured Simulation Results]
    AP --> AQ[Simulation CLI]
    AD -.-> AG[Strategy Backtesting - Planned]
    S -.-> AH[Machine Learning - Planned]

    S -.-> AI[FastAPI - Planned]
    AD -.-> AI
    AP -.-> AI
    AG -.-> AI
    AH -.-> AI

    AI -.-> AJ[React Dashboard - Planned]
```

### Database Schemas

| Schema | Responsibility | Status |
|---|---|---|
| market | Asset metadata and historical observations | Implemented |
| portfolio | Future persistent portfolio holdings and allocations | Reserved |
| analytics | Future persisted financial metrics and model results | Reserved |

The quantitative analytics, portfolio intelligence, and Monte Carlo simulation engines currently calculate financial results on demand.

Additional persistence tables will be introduced when required by future portfolio and analytical workflows.

The portfolio intelligence and simulation implementations do not require additional database migrations. Simulation paths are retained in memory rather than persisted to the market database.

```mermaid
erDiagram
    ASSETS ||--o{ DAILY_PRICES : contains

    ASSETS {
        integer asset_id PK
        varchar symbol UK
        varchar name
        varchar asset_type
        varchar sector
        varchar currency
        timestamp created_at
        timestamp updated_at
    }

    DAILY_PRICES {
        integer asset_id PK, FK
        date trading_date PK
        double open
        double high
        double low
        double close
        double adjusted_close
        bigint volume
        double dividends
        double stock_splits
        varchar source
        timestamp ingested_at
    }
```

### Quantitative Analytics Modules

| Module | Responsibility |
|---|---|
| market_data.py | Historical database retrieval and price alignment |
| validation.py | Financial and numerical input validation |
| exceptions.py | Domain-specific analytics exceptions |
| returns.py | Returns, compounding, and investment wealth |
| performance.py | Annualized returns and risk-adjusted performance |
| risk.py | Volatility and downside deviation |
| drawdown.py | Capital losses and drawdown duration |
| tail_risk.py | Historical and parametric tail risk |
| dependence.py | Correlation, covariance, and portfolio risk |
| service.py | Unified quantitative analytics interface |

### Portfolio Intelligence Modules

| Module | Responsibility |
|---|---|
| exceptions.py | Portfolio-specific exceptions |
| validation.py | Asset, weight, and numerical validation |
| constraints.py | Allocation bounds and feasibility checks |
| allocation.py | Portfolio construction and capital allocation |
| expected_returns.py | Expected return estimation |
| returns.py | Historical portfolio returns and wealth |
| performance.py | Portfolio-level performance and risk analytics |
| optimization.py | Constrained numerical portfolio optimization |
| frontier.py | Efficient frontier generation |
| risk_contribution.py | Portfolio risk decomposition and diversification |
| service.py | Unified portfolio intelligence interface |

### Monte Carlo Simulation Modules

| Module | Responsibility |
|---|---|
| config.py | Simulation configuration and resource limits |
| exceptions.py | Simulation-specific exceptions |
| validation.py | Financial and batch input validation |
| random.py | Reproducible random generation |
| gbm.py | Historical log-return calibration |
| multivariate.py | Correlated stochastic return generation |
| bootstrap.py | Joint empirical return resampling |
| portfolio.py | Portfolio wealth compounding |
| statistics.py | Outcome distributions and percentile bands |
| risk.py | Terminal loss and drawdown analytics |
| scenarios.py | Hypothetical scenario transformations |
| service.py | Unified simulation orchestration |

### Technical Documentation

- [System Architecture](docs/architecture.md)
- [Quantitative Analytics Methodology](docs/analytics.md)
- [Portfolio Construction and Optimization](docs/portfolio.md)
- [Monte Carlo Simulation](docs/simulation.md)

The documentation includes mathematical definitions, statistical assumptions, implementation conventions, architectural decisions, verification procedures, benchmarks, and financial calculation limitations.

## Supported Financial Assets

| Category | Symbols |
|---|---|
| Technology and related equities | AAPL, MSFT, NVDA, GOOGL, AMZN, META |
| Financial equities | JPM, GS |
| Healthcare equities | JNJ |
| Energy equities | XOM |
| Equity ETFs | SPY, QQQ, IWM |
| Gold ETF | GLD |
| Treasury bond ETF | TLT |

## Technology Stack

### Implemented

| Layer | Technologies |
|---|---|
| Programming | Python 3.12 |
| Numerical computing | NumPy |
| Stochastic simulation | NumPy PCG64, symmetric eigenvalue decomposition, historical bootstrap |
| Financial data analysis | Pandas |
| Statistical distributions | SciPy |
| Numerical portfolio optimization | SciPy Optimize, SLSQP |
| Columnar data storage | PyArrow, Parquet |
| Configuration | Pydantic, Pydantic Settings |
| Data ingestion | yfinance, Tenacity |
| Database | PostgreSQL 17 |
| ORM and connectivity | SQLAlchemy, Psycopg |
| Database migrations | Alembic |
| Infrastructure | Docker, Docker Compose |
| Testing | Pytest, pytest-cov |
| Code quality | Ruff |
| Continuous integration | GitHub Actions |
| Architecture documentation | Markdown, Mermaid |

### Planned

- Historical strategy backtesting
- Statsmodels statistical modelling
- Scikit-learn machine learning
- FastAPI REST API
- React and TypeScript
- Tailwind CSS
- Plotly interactive visualizations
- Production application deployment

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Docker Engine or Docker Desktop
- Docker Compose v2 or compatible newer version

### Installation

Clone the repository:

```bash
git clone https://github.com/Haniesreb312/QuantScope.git
cd QuantScope
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pip check
```

### Environment Configuration

On Windows:

```powershell
Copy-Item .env.example .env
```

On Linux or macOS:

```bash
cp .env.example .env
```

Configure a private PostgreSQL password in `.env`.

Ensure POSTGRES_PASSWORD and the password in QUANTSCOPE_DATABASE_URL are consistent.

Never commit the private `.env` file.

### Environment Verification

```bash
python scripts/verify_environment.py
```

### Start PostgreSQL

```bash
docker compose up -d --wait
docker compose ps
```

The development database is exposed locally on port 5434.

Verify database connectivity:

```bash
python scripts/verify_database.py
```

### Apply Database Migrations

```bash
python -m alembic upgrade head
python -m alembic current
python -m alembic check
```

Database migrations are version-controlled and should be used instead of manually creating application tables.

### Historical Market Data Ingestion

Download historical data for all supported assets:

```bash
python scripts/ingest_market_data.py --start 2020-01-01 --end 2025-01-01
```

Download selected assets:

```bash
python scripts/ingest_market_data.py --symbols AAPL MSFT SPY --start 2024-01-01 --end 2025-01-01
```

The start date is inclusive and the end date is exclusive.

Historical datasets are stored locally under `data/processed/`.

Market data ingestion is intended for local research and must comply with the applicable provider terms.

### Load Historical Data into PostgreSQL

```bash
python scripts/load_market_database.py --start 2020-01-01 --end 2025-01-01
```

Load selected assets:

```bash
python scripts/load_market_database.py --symbols AAPL MSFT SPY --start 2020-01-01 --end 2025-01-01
```

Only datasets matching the requested date-range filenames are loaded.

Repeated execution does not produce duplicate records.

### Verify Database Integrity

```bash
python scripts/verify_database_integrity.py --start 2020-01-01 --end 2025-01-01
```

The verification script independently compares all supported assets for the requested period against their original Parquet datasets using a read-only database transaction.

## Running Quantitative Analytics

The historical analytics CLI requires a configured PostgreSQL database containing the requested historical observations.

### Default Historical Analysis

```bash
python scripts/run_analytics.py
```

The default configuration analyzes:

- All 15 supported financial assets.
- Historical observations from 2020 through 2024.
- Adjusted closing prices.
- 252 return periods per year.
- A zero annual risk-free rate.
- A 95% tail risk confidence level.
- A hypothetical initial investment of $10,000 per asset.

### Customized Historical Analysis

```bash
python scripts/run_analytics.py --symbols AAPL MSFT SPY GLD TLT --start 2022-01-01 --end 2025-01-01 --risk-free-rate 0.03 --confidence-level 0.99 --initial-investment 25000
```

This configuration analyzes five selected assets using a three-year historical period, a 3% annual risk-free rate, 99% tail risk confidence, and a hypothetical initial investment of $25,000 per asset.

### Available Command-Line Parameters

| Parameter | Default | Description |
|---|---|---|
| --symbols | All supported assets | Financial assets to analyze |
| --start | 2020-01-01 | Inclusive historical start date |
| --end | 2025-01-01 | Exclusive historical end date |
| --periods-per-year | 252 | Return annualization frequency |
| --risk-free-rate | 0.0 | Effective annual risk-free rate |
| --confidence-level | 0.95 | VaR and Expected Shortfall confidence |
| --initial-investment | 10000 | Initial investment per asset |
| --price-field | adjusted_close | Historical price field |

Display available arguments:

```bash
python scripts/run_analytics.py --help
```

The annualization frequency is a calculation parameter.

Changing it does not resample the daily historical dataset.

### Generated Analytical Datasets

| Dataset | Description |
|---|---|
| Prices | Aligned historical asset prices |
| Simple returns | Percentage changes between price observations |
| Log returns | Logarithmic price changes |
| Cumulative returns | Compounded historical returns |
| Wealth index | Historical growth of initial investment |
| Drawdowns | Historical declines from running peaks |
| Covariance | Periodic sample covariance matrix |
| Annualized covariance | Annualized asset covariance matrix |
| Pearson correlation | Linear asset dependence |
| Spearman correlation | Rank-based asset dependence |
| Financial summary | Sixteen financial metrics per asset |

### Financial Summary Metrics

| Metric | Description |
|---|---|
| total_return | Compounded return over the selected period |
| annualized_return | Geometric annualized return |
| annualized_arithmetic_return | Annualized mean periodic return |
| daily_volatility | Standard deviation of daily returns |
| annualized_volatility | Annualized sample volatility |
| annualized_downside_deviation | Annualized downside risk |
| sharpe_ratio | Risk-adjusted excess return |
| sortino_ratio | Downside-risk-adjusted excess return |
| max_drawdown | Largest historical peak-to-trough decline |
| current_drawdown | Drawdown at the final observation |
| max_drawdown_duration | Longest period below a historical peak |
| historical_var | Empirical loss quantile |
| historical_expected_shortfall | Mean empirical tail loss |
| parametric_var | Normal-distribution loss quantile |
| parametric_expected_shortfall | Normal-distribution mean tail loss |
| final_wealth | Final hypothetical investment value |

Financial calculations retain floating-point decimal values internally.

Percentage conversion and rounding are performed by the presentation layer.

Drawdown duration is measured in trading observations rather than calendar days.

Tail risk measurements retain the daily frequency of the historical input data.

### Independent Analytics Verification

Verify historical data retrieval:

```bash
python scripts/verify_analytics_data.py
```

Verify financial return calculations:

```bash
python scripts/verify_financial_returns.py
```

Verify annualized performance and risk-adjusted ratios:

```bash
python scripts/verify_financial_performance.py
```

Verify drawdown and tail risk calculations:

```bash
python scripts/verify_financial_risk.py
```

Verify financial dependence and portfolio volatility:

```bash
python scripts/verify_financial_dependence.py
```

These scripts compare calculated financial results against mathematical identities and independent numerical calculations.

## Running Portfolio Intelligence

The portfolio intelligence CLI provides a configurable interface for portfolio construction, optimization, historical performance, efficient frontier generation, and risk decomposition.

It requires a configured PostgreSQL database containing historical market data for the requested assets and date range.

### Supported Portfolio Methods

| Method | Description |
|---|---|
| equal_weight | Allocate capital uniformly across assets |
| custom_weight | Use explicitly specified asset allocations |
| minimum_variance | Minimize estimated portfolio variance |
| maximum_sharpe | Maximize expected excess return per unit of volatility |
| target_return | Minimize variance at a specified expected return |

### Default Portfolio Analysis

```bash
python scripts/run_portfolio.py
```

The default configuration uses:

- All 15 supported financial assets.
- Historical observations from 2020 through 2024.
- Equal-weight portfolio construction.
- Constant-weight historical strategy.
- Adjusted closing prices.
- An initial portfolio capital of $10,000.
- Historical arithmetic expected return estimation.
- 252 return observations per year.
- A zero annual risk-free rate.
- A 95% tail risk confidence level.
- A fully invested, long-only allocation.
- 50 efficient frontier points.

### Minimum-Variance Portfolio

```bash
python scripts/run_portfolio.py --method minimum_variance --max-weight 0.25
```

This configuration minimizes estimated portfolio variance while limiting each asset to a maximum allocation of 25%.

### Maximum-Sharpe Portfolio

```bash
python scripts/run_portfolio.py --method maximum_sharpe --max-weight 0.25 --initial-capital 100000 --frontier-points 50
```

This configuration maximizes the expected Sharpe ratio subject to long-only allocation constraints.

The current maximum-Sharpe implementation requires a sufficiently well-conditioned positive definite covariance matrix and at least one feasible portfolio with positive expected excess return.

### Target-Return Portfolio

```bash
python scripts/run_portfolio.py --method target_return --target-return 0.20 --max-weight 0.25 --initial-capital 50000 --frontier-points 25
```

This configuration minimizes portfolio variance while targeting an expected annual arithmetic return of 20%.

The specified target must lie within the feasible expected return range.

The target is a model input rather than a guarantee of realized investment performance.

### Custom-Weight Portfolio

```bash
python scripts/run_portfolio.py --symbols AAPL MSFT SPY GLD TLT --method custom_weight --weights AAPL=0.25 MSFT=0.25 SPY=0.20 GLD=0.20 TLT=0.10
```

Custom portfolio allocations must sum to one.

The engine validates the provided asset labels and rejects invalid allocation totals rather than silently normalizing them.

### Buy-and-Hold Portfolio

```bash
python scripts/run_portfolio.py --symbols AAPL MSFT SPY GLD TLT --method custom_weight --weights AAPL=0.25 MSFT=0.25 SPY=0.20 GLD=0.20 TLT=0.10 --strategy buy_and_hold --initial-capital 25000 --start 2022-01-01 --end 2025-01-01 --risk-free-rate 0.03 --confidence-level 0.99 --no-frontier
```

This configuration demonstrates custom allocation analysis with:

- Five financial assets.
- A three-year historical analysis period.
- A hypothetical initial portfolio value of $25,000.
- A buy-and-hold historical strategy.
- A 3% annual risk-free rate.
- A 99% tail risk confidence level.
- Efficient frontier generation disabled.

### Exponential Expected Return Estimation

```bash
python scripts/run_portfolio.py --expected-return-method exponential --exponential-span 60
```

The exponentially weighted estimator assigns greater importance to more recent historical return observations.

The span controls the rate at which observation weights decay.

It does not represent a fixed rolling window containing only the specified number of observations.

### Disable Efficient Frontier Generation

```bash
python scripts/run_portfolio.py --method minimum_variance --max-weight 0.25 --no-frontier
```

Efficient frontier generation can be disabled when only portfolio allocation, optimization, historical performance, and risk decomposition are required.

### Available Portfolio CLI Parameters

| Parameter | Default | Description |
|---|---|---|
| --symbols | All supported assets | Financial asset universe |
| --start | 2020-01-01 | Inclusive historical start date |
| --end | 2025-01-01 | Exclusive historical end date |
| --method | equal_weight | Portfolio construction method |
| --strategy | constant_weight | Historical holding strategy |
| --weights | None | Custom SYMBOL=WEIGHT allocations |
| --initial-capital | 10000 | Initial total portfolio capital |
| --periods-per-year | 252 | Annualization frequency |
| --risk-free-rate | 0.0 | Annual risk-free rate |
| --confidence-level | 0.95 | Tail risk confidence level |
| --min-weight | 0.0 | Minimum individual asset weight |
| --max-weight | 1.0 | Maximum individual asset weight |
| --target-return | None | Expected return optimization target |
| --expected-return-method | historical_mean | Expected return estimation method |
| --exponential-span | 60 | Exponential weighting span |
| --frontier-points | 50 | Requested efficient frontier points |
| --no-frontier | Disabled | Skip frontier generation |
| --price-field | adjusted_close | Historical price field |

Display available portfolio arguments:

```bash
python scripts/run_portfolio.py --help
```

Financial rates and portfolio weights are expressed as decimal values.

For example, 25% is represented as 0.25.

## Portfolio Intelligence Python Interface

The portfolio service provides a reusable programmatic interface for future quantitative modules and API integration.

### Database-Backed Portfolio Analysis

```python
from datetime import date

from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_market_portfolio,
)

config = PortfolioConfig(
    method="maximum_sharpe",
    strategy="constant_weight",
    initial_capital=100000.0,
    periods_per_year=252,
    annual_risk_free_rate=0.0,
    confidence_level=0.95,
    constraints=PortfolioConstraints(
        min_weight=0.0,
        max_weight=0.25,
    ),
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
print(result.expected_sharpe_ratio)
print(result.asset_summary)
print(result.performance.final_wealth)
print(result.frontier.points)
```

### Database-Independent Portfolio Analysis

The portfolio engine can also analyze an existing historical price DataFrame without retrieving data from PostgreSQL.

```python
import pandas as pd

from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_portfolio,
)

prices = pd.DataFrame(
    {
        "ASSET_A": [100.0, 102.0, 101.0, 105.0, 108.0],
        "ASSET_B": [100.0, 101.0, 103.0, 102.0, 106.0],
    }
)

config = PortfolioConfig(
    method="equal_weight",
    initial_capital=10000.0,
    include_frontier=False,
)

result = analyze_portfolio(
    prices,
    config=config,
)

print(result.weights)
print(result.performance.wealth)
print(result.risk_contributions.contributions)
```

The example uses synthetic historical prices for software demonstration purposes.

### Structured Portfolio Results

| Attribute | Description |
|---|---|
| config | Portfolio analysis configuration |
| prices | Historical asset price matrix |
| asset_returns | Historical asset return matrix |
| expected_returns | Estimated annual asset returns |
| annualized_covariance | Annualized covariance matrix |
| weights | Validated portfolio allocations |
| capital_allocations | Monetary asset allocations |
| expected_portfolio_return | Estimated portfolio return |
| expected_portfolio_volatility | Estimated portfolio volatility |
| expected_sharpe_ratio | Expected risk-adjusted return |
| minimum_feasible_return | Minimum feasible expected return |
| maximum_feasible_return | Maximum feasible expected return |
| performance | Historical portfolio performance results |
| risk_contributions | Risk decomposition and concentration statistics |
| optimization | Optional optimizer result |
| frontier | Optional efficient frontier result |
| asset_summary | Asset-level portfolio composition |

### Portfolio Asset Summary

| Column | Description |
|---|---|
| weight | Asset allocation |
| capital_allocation | Monetary asset allocation |
| expected_return | Estimated annual asset return |
| expected_return_contribution | Asset contribution to expected portfolio return |
| asset_volatility | Annualized individual asset volatility |
| variance_contribution | Asset contribution to portfolio variance |
| component_risk_contribution | Asset contribution to portfolio volatility |
| percentage_risk_contribution | Relative contribution to portfolio volatility |

### Efficient Frontier Results

The efficient frontier service provides two aligned DataFrames.

The points DataFrame contains:

- Target expected return.
- Achieved expected return.
- Portfolio variance.
- Portfolio volatility.
- Expected Sharpe ratio.
- Solver iteration count.

The weights DataFrame contains the corresponding asset allocation for each generated portfolio.

The default frontier contains 50 requested points.

Supported point counts range from 2 to 500.

Degenerate return ranges may produce a single distinct frontier point.

### Historical Portfolio Strategies

#### Constant Weight

Portfolio allocations are restored at each return observation.

The periodic portfolio return is the weighted sum of the corresponding asset returns:

$$
r_{p,t} = \sum_{i=1}^{n} w_i r_{i,t}
$$

Portfolio wealth is calculated through compounding:

$$
V_t = V_0 \prod_{k=1}^{t}(1+r_{p,k})
$$

#### Buy and Hold

Initial allocations are held without rebalancing.

Historical wealth is calculated using the relative price evolution of the initially allocated assets:

$$
V_t = V_0 \sum_{i=1}^{n}w_i\frac{P_{i,t}}{P_{i,0}}
$$

Asset weights evolve over time.

When adjusted closing prices are used, the calculation represents total-return exposure rather than literal fixed-share holdings with cash dividends.

## Portfolio Mathematical Methodology

### Expected Portfolio Return

$$
E[R_p] = w^T\mu
$$

### Portfolio Variance

$$
\sigma_p^2 = w^T\Sigma w
$$

### Portfolio Volatility

$$
\sigma_p = \sqrt{w^T\Sigma w}
$$

### Expected Sharpe Ratio

$$
S_p = \frac{w^T\mu-R_f}{\sqrt{w^T\Sigma w}}
$$

### Allocation Constraints

$$
\sum_{i=1}^{n}w_i = 1
$$

$$
w_{\min} \leq w_i \leq w_{\max}
$$

### Risk Contribution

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

Component risk contributions reconcile with total portfolio volatility:

$$
\sum_{i=1}^{n}CRC_i = \sigma_p
$$

### Diversification Ratio

$$
DR = \frac{\sum_{i=1}^{n}w_i\sigma_i}{\sigma_p}
$$

### Concentration Index

$$
HHI = \sum_{i=1}^{n}w_i^2
$$

### Effective Asset Count

$$
N_{\mathrm{effective}} = \frac{1}{HHI}
$$

See [Portfolio Construction and Optimization](docs/portfolio.md) for detailed optimization objectives, numerical methodology, statistical assumptions, and implementation limitations.

## Independent Portfolio Verification

Verify expected portfolio returns and historical investment growth:

```bash
python scripts/verify_portfolio_returns.py
```

Verify portfolio performance, historical holding strategies, and risk analytics:

```bash
python scripts/verify_portfolio_performance.py
```

Verify constrained portfolio optimization:

```bash
python scripts/verify_portfolio_optimization.py
```

Verify efficient frontier generation and portfolio risk contributions:

```bash
python scripts/verify_portfolio_frontier.py
```

### Verification Coverage

| Verification Script | Mathematical Checks |
|---|---:|
| Portfolio returns | 9 |
| Portfolio performance | 14 |
| Portfolio optimization | 25 |
| Efficient frontier and risk contributions | 25 |
| Total | 73 |

All 73 dedicated portfolio mathematical verification checks passed against the local historical financial dataset.

These checks supplement the automated unit and PostgreSQL integration tests.

## Monte Carlo Simulation and Scenario Analysis

QuantScope includes a portfolio Monte Carlo simulation engine
integrating historical market data, constrained portfolio optimization,
correlated stochastic modeling, and probabilistic financial risk.

### Simulation Capabilities

- Multivariate Geometric Brownian Motion with calibrated covariance.
- Joint historical bootstrap resampling.
- Constant-weight and buy-and-hold portfolio strategies.
- Equal, custom, and optimized portfolio allocations.
- Reproducible random generation and effective seed reporting.
- Batched simulation with configurable resource limits.
- Terminal wealth distributions and percentile projections.
- Probability of loss, profit, and target achievement.
- Simulated Value at Risk and Expected Shortfall.
- Maximum drawdown analysis.
- Monte Carlo sampling standard errors.
- Predefined and custom financial stress scenarios.

### Run a simulation

```bash
python scripts/run_simulation.py
```

### Combine portfolio optimization and Monte Carlo simulation

```bash
python scripts/run_simulation.py --allocation maximum_sharpe --max-weight 0.25 --target-return 0.10
```

### Evaluate a hypothetical financial stress scenario

```bash
python scripts/run_simulation.py --method historical_bootstrap --scenario severe_stress
```

### Configure a custom portfolio

```bash
python scripts/run_simulation.py --symbols AAPL MSFT SPY --allocation custom_weight --weights AAPL=0.4 MSFT=0.3 SPY=0.3 --simulations 5000 --horizon 126
```

### Simulation Engineering Highlights

The default 15-asset simulation generates 37.8 million individual
asset return observations across 10,000 portfolio paths.

Asset returns are generated in workload-limited batches. The retained
portfolio wealth matrix occupies approximately 19.30 MiB, excluding
temporary calculation arrays.

Both return models have been independently verified against the
locally stored historical market dataset.

The Monte Carlo engine integrates directly with QuantScope's existing
portfolio optimization service and PostgreSQL market data layer.

All simulation outcomes are hypothetical and depend on historical
calibration and model assumptions.

### Python Service Example

```python
from datetime import date

from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.service import simulate_market_portfolio

result = simulate_market_portfolio(
    symbols=["AAPL", "MSFT", "SPY"],
    start=date(2020, 1, 1),
    end=date(2025, 1, 1),
    config=SimulationConfig(
        num_simulations=1000,
        horizon=63,
        target_return=0.10,
        seed=42,
    ),
)

print(result.statistics.mean_terminal_wealth)
print(result.statistics.probability_of_loss)
print(result.risk.value_at_risk)
print(result.risk.expected_shortfall)
```

The service also supports supplied historical price DataFrames through `simulate_portfolio()`.

### Independent Simulation Verification

```bash
python scripts/verify_simulation_calibration.py
python scripts/verify_simulation_multivariate.py
python scripts/verify_simulation_bootstrap.py
python scripts/verify_simulation_portfolio.py
python scripts/verify_simulation_risk.py
python scripts/verify_simulation_scenarios.py
python scripts/verify_simulation_service.py
```

The verification scripts use the original locally ingested historical dataset. Automated tests use synthetic data and do not require live market downloads.

See [Monte Carlo technical documentation](docs/simulation.md)
for mathematical methodology, configuration, verification benchmarks,
Python usage, and limitations.

## Testing

### Unit Tests

```bash
python -m pytest tests/unit -v
```

Generate a coverage report:

```bash
python -m pytest tests/unit --cov=quantscope --cov-report=term-missing --cov-fail-under=90
```

Execute only the analytics unit tests:

```bash
python -m pytest tests/unit -k analytics -v
```

Execute only the portfolio unit tests:

```bash
python -m pytest tests/unit -k portfolio -v
```

Execute portfolio numerical edge-case tests:

```bash
python -m pytest tests/unit/test_portfolio_edge_cases.py -v
```

Execute portfolio optimization tests:

```bash
python -m pytest tests/unit/test_portfolio_optimization.py -v
```

Execute only simulation unit tests with strict warning enforcement:

```bash
python -m pytest tests/unit -k simulation -v -W error
```

### PostgreSQL Integration Tests

Start the isolated test database:

```bash
docker compose -f compose.test.yml up -d --wait
```

Configure the disposable test connection on Windows:

```powershell
$env:QUANTSCOPE_TEST_DATABASE_URL = "postgresql+psycopg://quantscope_test_user:quantscope_test_password@127.0.0.1:5435/quantscope_test"
```

On Linux or macOS:

```bash
export QUANTSCOPE_TEST_DATABASE_URL="postgresql+psycopg://quantscope_test_user:quantscope_test_password@127.0.0.1:5435/quantscope_test"
```

Execute integration tests:

```bash
python -m pytest tests/integration -v
```

Execute only analytics integration tests:

```bash
python -m pytest tests/integration/test_analytics_integration.py -v
```

Execute only portfolio integration tests:

```bash
python -m pytest tests/integration/test_portfolio_integration.py -v
```

Execute only simulation integration tests:

```bash
python -m pytest tests/integration/test_simulation_integration.py -v -W error
```

Execute all simulation-specific tests with the isolated test database running:

```bash
python -m pytest tests -k simulation -q -W error
```

Run the complete test suite:

```bash
python -m pytest tests/unit tests/integration --cov=quantscope --cov-report=term-missing --cov-fail-under=90
```

Stop the temporary test database:

```bash
docker compose -f compose.test.yml down
```

Remove the temporary environment variable on Windows:

```powershell
Remove-Item Env:QUANTSCOPE_TEST_DATABASE_URL -ErrorAction SilentlyContinue
```

On Linux or macOS:

```bash
unset QUANTSCOPE_TEST_DATABASE_URL
```

Integration tests use synthetic financial observations and a separate database on port 5435.

The test credentials are intentionally disposable and must not be reused in development or production environments.

Automated tests do not require live market data downloads.

The development database on port 5434 must not be used as the disposable integration testing database.

### Code Quality

```bash
ruff check src tests scripts migrations
ruff format --check src tests scripts migrations
python -m pip check
```

Automatically format project Python files:

```bash
ruff format src tests scripts migrations
```

### Continuous Integration

The GitHub Actions workflow is configured to perform:

- Linux and Windows unit testing
- Dependency compatibility verification
- Ruff linting and formatting checks
- PostgreSQL integration testing on Linux
- Alembic migration verification
- Minimum 90% code coverage enforcement

The latest local development checkpoint contains 2,167 passing automated tests with 96.60% combined code coverage.

GitHub Actions results are reported separately through the repository CI workflow.

## Project Structure

```text
QuantScope/
|-- src/quantscope/
|   |-- core/
|   |-- ingestion/
|   |-- validation/
|   |-- transformation/
|   |-- database/
|   |   |-- models/
|   |   |-- base.py
|   |   |-- connection.py
|   |   |-- exceptions.py
|   |   |-- loader.py
|   |   |-- repositories.py
|   |   `-- session.py
|   |-- analytics/
|   |   |-- dependence.py
|   |   |-- drawdown.py
|   |   |-- exceptions.py
|   |   |-- market_data.py
|   |   |-- performance.py
|   |   |-- returns.py
|   |   |-- risk.py
|   |   |-- service.py
|   |   |-- tail_risk.py
|   |   `-- validation.py
|   |-- portfolio/
|   |   |-- allocation.py
|   |   |-- constraints.py
|   |   |-- exceptions.py
|   |   |-- expected_returns.py
|   |   |-- frontier.py
|   |   |-- optimization.py
|   |   |-- performance.py
|   |   |-- returns.py
|   |   |-- risk_contribution.py
|   |   |-- service.py
|   |   `-- validation.py
|   |-- simulation/
|   |   |-- bootstrap.py
|   |   |-- config.py
|   |   |-- exceptions.py
|   |   |-- gbm.py
|   |   |-- multivariate.py
|   |   |-- portfolio.py
|   |   |-- random.py
|   |   |-- risk.py
|   |   |-- scenarios.py
|   |   |-- service.py
|   |   |-- statistics.py
|   |   `-- validation.py
|   |-- backtesting/
|   |-- ml/
|   `-- api/
|-- frontend/
|-- data/
|   |-- raw/
|   `-- processed/
|-- tests/
|   |-- unit/
|   |   |-- test_portfolio_edge_cases.py
|   |   |-- test_portfolio_foundation.py
|   |   |-- test_portfolio_frontier.py
|   |   |-- test_portfolio_optimization.py
|   |   |-- test_portfolio_performance.py
|   |   |-- test_portfolio_returns.py
|   |   |-- test_portfolio_risk_contribution.py
|   |   |-- test_portfolio_service.py
|   |   |-- test_simulation_bootstrap.py
|   |   |-- test_simulation_cli.py
|   |   |-- test_simulation_edge_cases.py
|   |   |-- test_simulation_foundation.py
|   |   |-- test_simulation_gbm.py
|   |   |-- test_simulation_multivariate.py
|   |   |-- test_simulation_portfolio.py
|   |   |-- test_simulation_risk.py
|   |   |-- test_simulation_scenarios.py
|   |   |-- test_simulation_service.py
|   |   |-- test_simulation_statistics.py
|   |   `-- test_simulation_validation.py
|   `-- integration/
|       |-- test_analytics_integration.py
|       |-- test_database_integration.py
|       |-- test_loader_integration.py
|       |-- test_portfolio_integration.py
|       `-- test_simulation_integration.py
|-- notebooks/
|-- scripts/
|   |-- ingest_market_data.py
|   |-- load_market_database.py
|   |-- run_analytics.py
|   |-- run_portfolio.py
|   |-- run_simulation.py
|   |-- verify_environment.py
|   |-- verify_analytics_data.py
|   |-- verify_database.py
|   |-- verify_database_integrity.py
|   |-- verify_financial_returns.py
|   |-- verify_financial_performance.py
|   |-- verify_financial_risk.py
|   |-- verify_financial_dependence.py
|   |-- verify_portfolio_returns.py
|   |-- verify_portfolio_performance.py
|   |-- verify_portfolio_optimization.py
|   |-- verify_portfolio_frontier.py
|   |-- verify_simulation_bootstrap.py
|   |-- verify_simulation_calibration.py
|   |-- verify_simulation_multivariate.py
|   |-- verify_simulation_portfolio.py
|   |-- verify_simulation_risk.py
|   |-- verify_simulation_scenarios.py
|   `-- verify_simulation_service.py
|-- docs/
|   |-- architecture.md
|   |-- analytics.md
|   |-- portfolio.md
|   `-- simulation.md
|-- migrations/
|-- .github/workflows/
|-- .env.example
|-- .gitignore
|-- alembic.ini
|-- compose.yml
|-- compose.test.yml
|-- pyproject.toml
`-- requirements-dev.lock.txt
```

The project structure highlights the principal implemented modules and selected portfolio and simulation test files.

Some package initialization files and supporting test utilities are omitted for readability.

## Development Roadmap

### Foundation and Data Engineering

- [x] Project foundation and architecture
- [x] Financial data ingestion
- [x] Data normalization and validation
- [x] Parquet persistence
- [x] PostgreSQL database integration
- [x] Version-controlled database migrations
- [x] Transactional historical data loading
- [x] Idempotent database upserts
- [x] Independent numerical integrity verification
- [x] Automated unit and integration testing

### Quantitative Analytics

- [x] Historical market data retrieval
- [x] Financial analytics input validation
- [x] Simple and logarithmic returns
- [x] Cumulative returns and investment wealth
- [x] Geometric and arithmetic annualized returns
- [x] Volatility and downside deviation
- [x] Sharpe and Sortino ratios
- [x] Drawdown and duration analysis
- [x] Historical and parametric Value at Risk
- [x] Historical and parametric Expected Shortfall
- [x] Correlation and covariance matrices
- [x] Rolling asset correlations
- [x] Portfolio variance and volatility
- [x] Unified quantitative analytics service
- [x] Financial analysis command-line interface
- [x] Mathematical verification and regression testing

### Portfolio Intelligence

- [x] Portfolio exceptions and input validation
- [x] Portfolio weight and allocation constraints
- [x] Allocation feasibility validation
- [x] Equal-weight portfolio construction
- [x] Custom-weight portfolio construction
- [x] Monetary capital allocation
- [x] Historical arithmetic expected return estimation
- [x] Exponentially weighted expected return estimation
- [x] Constant-weight historical portfolio analysis
- [x] Buy-and-hold historical portfolio analysis
- [x] Historical portfolio wealth calculations
- [x] Portfolio performance and risk analytics
- [x] Minimum-variance portfolio optimization
- [x] Maximum-Sharpe portfolio optimization
- [x] Target-return portfolio optimization
- [x] Feasible expected return range estimation
- [x] Efficient frontier generation
- [x] Portfolio risk contribution analysis
- [x] Diversification ratio
- [x] Portfolio concentration index
- [x] Effective asset count
- [x] Unified portfolio intelligence service
- [x] Portfolio command-line interface
- [x] Portfolio numerical edge-case testing
- [x] PostgreSQL portfolio integration testing
- [x] Portfolio technical documentation

### Monte Carlo Simulation

- [x] Simulation configuration and validation
- [x] Reproducible random number generation
- [x] Parametric return simulation
- [x] Multivariate correlated return simulation
- [x] Historical bootstrap simulation
- [x] Portfolio wealth path generation
- [x] Portfolio outcome distributions
- [x] Probabilistic risk measurements
- [x] Loss probability estimation
- [x] Simulation percentile analysis
- [x] Scenario and sensitivity analysis
- [x] Unified simulation service
- [x] Simulation command-line interface
- [x] Simulation testing and mathematical verification

### Strategy Backtesting

- [ ] Historical strategy backtesting
- [ ] Chronological estimation windows
- [ ] Out-of-sample portfolio evaluation
- [ ] Look-ahead bias prevention
- [ ] Portfolio rebalancing strategies
- [ ] Periodic portfolio reoptimization
- [ ] Portfolio turnover calculations
- [ ] Transaction cost modelling
- [ ] Benchmark comparison
- [ ] Historical strategy performance reports
- [ ] Backtesting service
- [ ] Backtesting verification and testing

### Machine Learning

- [ ] Financial feature engineering
- [ ] Time-series validation
- [ ] Baseline volatility models
- [ ] Machine learning volatility forecasting
- [ ] Model performance evaluation
- [ ] Forecast comparison
- [ ] Model persistence
- [ ] Model inference service

### Backend Application

- [ ] FastAPI REST API
- [ ] API request and response validation
- [ ] Market data endpoints
- [ ] Financial analytics endpoints
- [ ] Portfolio intelligence endpoints
- [ ] Simulation endpoints
- [ ] Backtesting endpoints
- [ ] Machine learning inference endpoints
- [ ] API error handling
- [ ] API documentation
- [ ] API integration testing
- [ ] Resource limits and operational safeguards

### Frontend Application

- [ ] Interactive React dashboard
- [ ] Responsive application layout
- [ ] Historical market visualizations
- [ ] Financial performance visualizations
- [ ] Financial risk visualizations
- [ ] Asset correlation heatmaps
- [ ] Portfolio allocation visualizations
- [ ] Interactive portfolio optimization
- [ ] Interactive efficient frontier
- [ ] Portfolio risk contribution visualizations
- [ ] Monte Carlo simulation interface
- [ ] Historical backtesting interface
- [ ] Machine learning forecast visualization
- [ ] Frontend automated testing

### Production Deployment

- [ ] Production application configuration
- [ ] Market data licensing and usage rights review
- [ ] Production database configuration
- [ ] Backend containerization
- [ ] Frontend production build
- [ ] Security and operational configuration
- [ ] Application deployment
- [ ] Production health monitoring
- [ ] Final project documentation
- [ ] Public demonstration environment

## Data Sources and Limitations

The initial development provider uses Yahoo Finance through the yfinance library for research and development purposes.

Downloaded financial datasets are excluded from version control.

The current historical universe contains 15 USD-denominated financial instruments and covers five years of daily observations.

Database integrity verification confirms that persisted financial observations match the local source datasets.

It does not establish independent market price accuracy.

Trading calendar completeness has not been independently verified against an official exchange calendar.

Historical prices have not been reconciled against an independent market data provider.

### Financial and Statistical Limitations

- Historical performance does not predict future returns.
- Asset correlations may change across estimation periods.
- Annualized estimates depend on statistical assumptions.
- Normal distribution models may underestimate extreme risks.
- Parametric loss estimates may exceed economically feasible losses for an unleveraged investment.
- Historical tail risk estimates depend on sample size.
- Annualization from short historical periods may be misleading.
- The unified asset analytics service currently requires all mandatory financial metrics to be mathematically defined.
- Nearly constant returns and extreme floating-point inputs require additional numerical hardening.
- Missing observations are not silently interpolated.
- Missing trading sessions shared by every asset are not independently detected using an official exchange calendar.
- Transaction costs, taxes, and market impact are not included in the current analytics engine.

### Portfolio Optimization Limitations

- Expected return estimates are uncertain statistical inputs.
- Historical arithmetic expected returns are not guaranteed realized returns.
- Covariance estimates are sensitive to historical observation periods.
- Historical optimized performance is currently evaluated in-sample.
- No out-of-sample strategy profitability has been established.
- The portfolio optimization engine currently supports long-only, fully invested portfolios.
- Short selling, leverage, and cash allocations are not supported.
- Allocation constraints are uniform across assets.
- Asset-specific constraint customization is not yet implemented.
- Maximum-Sharpe optimization requires positive feasible expected excess return.
- Maximum-Sharpe optimization rejects certain singular and poorly conditioned covariance matrices.
- Covariance regularization is not yet implemented.
- Efficient frontiers are discrete numerical approximations.
- Degenerate covariance cases may require additional dominance filtering.
- Near-degenerate optimization inputs require further numerical hardening.
- Risk contribution measurements describe the specified initial allocation rather than evolving buy-and-hold exposures.
- Effective asset count measures concentration rather than statistical independence.
- Historical and expected Sharpe ratios use slightly different annual risk-free rate conventions.
- Frozen result dataclasses do not make contained pandas objects immutable.
- Some defensive numerical error branches remain untested.

### Historical Strategy Limitations

- Constant-weight portfolios assume rebalancing at every return observation.
- Buy-and-hold calculations using adjusted closing prices represent total-return exposure.
- Real-world trading execution is not simulated.
- Fractional share restrictions are not modeled.
- Transaction fees and taxes are excluded.
- Historical portfolio analysis is not a complete investment strategy backtest.
- Survivorship and asset selection biases may affect historical comparisons.
- Chronological portfolio estimation and out-of-sample evaluation remain planned.

### Monte Carlo Simulation Limitations

- GBM assumes stationary parameters and independent normally distributed log-return increments across periods.
- Historical bootstrap preserves contemporaneous empirical dependence, not temporal autocorrelation or volatility clustering.
- Scenario parameters are hypothetical and preserve log-return correlations for positive volatility multipliers and nonconstant assets.
- Portfolio optimization and simulation may share the same historical calibration sample.
- Pointwise wealth percentile bands are not simultaneous confidence bands or individual paths.
- Monte Carlo standard errors quantify sampling uncertainty conditional on the fitted model, not model uncertainty.
- Small effective tail samples can produce unstable risk estimates.
- Simulation targets represent total horizon returns, not annualized optimization targets.
- Transaction costs, taxes, slippage, liquidity effects, and currency conversion are excluded.
- Historical periods are assumed equally spaced; annualization frequency does not resample observations.
- Per-request workload limits do not provide aggregate concurrent-request protection.
- Read-only NumPy arrays and frozen dataclasses do not make all result objects deeply immutable.
- Reproducibility depends on historical inputs, configuration, and the numerical environment.

### Deployment Limitations

Public deployment requires an appropriate market data provider, suitable usage rights, and additional operational security.

The right to redistribute historical market data and publish derived financial outputs must be reviewed before public distribution.

The current application is intended for local development and quantitative research.

Production API serialization, authentication requirements, aggregate concurrent-request resource controls, and deployment safeguards have not yet been implemented.

The dependency snapshot records the local Windows development environment and is not a fully portable dependency lockfile.

## Next Development Phase

The next planned development phase is historical strategy backtesting.

The backtesting engine will introduce chronological estimation windows, periodic portfolio reoptimization, realistic rebalancing schedules, transaction cost modelling, benchmark comparison, and explicit controls against look-ahead bias.

It will build on the completed financial analytics, portfolio intelligence, and Monte Carlo simulation services. Machine learning volatility forecasting, FastAPI integration, the React dashboard, and deployment remain subsequent phases.

## Disclaimer

QuantScope is a financial research and analytics project.

It does not provide personalized investment advice, execute real-money trades, or guarantee investment performance.

All financial calculations, historical analyses, risk estimates, portfolio optimization results, and hypothetical simulation outputs are intended for educational, research, and software engineering purposes.

Historical optimization results should not be interpreted as recommendations to purchase or sell specific financial assets.

## Author

**Hani Esreb**

Master's Student in Data Science - TU Wien

[GitHub](https://github.com/Haniesreb312)

---

Developed as an independent quantitative finance and data science engineering project.


## Historical Portfolio Backtesting

QuantScope includes a chronological backtesting engine for evaluating
historical investment strategies with configurable transaction costs,
rebalancing schedules, and portfolio optimization.

### Backtesting capabilities

- Equal-weight and custom-weight portfolios
- Minimum-variance, maximum-Sharpe, and target-return optimization
- Rolling and expanding historical estimation windows
- Delayed execution and chronological allocation planning
- Transaction costs, turnover, and historical portfolio wealth
- Benchmark-relative performance and market exposure
- Sharpe, Sortino, Calmar, drawdown, VaR, and Expected Shortfall
- Walk-forward allocation evaluation
- Command-line reports and JSON summaries

### Run a historical backtest

    python scripts/run_backtest.py --symbols AAPL MSFT SPY --method minimum_variance --window expanding --max-weight 0.60 --benchmark SPY

### Verified testing baseline

As of December 14, 2026:

- 3,175 passing unit tests
- 114 passing PostgreSQL integration tests
- 3,289 total passing automated tests
- 95.37% overall code coverage
- 18,870 independently verified historical market observations

See [Historical Backtesting Documentation](docs/backtesting.md)
for architecture, methodology, configuration, usage, and limitations.

Historical research results are not predictions of future performance.

## Machine Learning and Volatility Forecasting

QuantScope includes a leakage-aware financial volatility forecasting
engine with statistical baselines, Ridge regression, random forest,
and histogram gradient boosting.

Capabilities include chronological feature engineering, forward
volatility targets, purged temporal splitting, rolling and expanding
walk-forward validation, validation-based model selection, reserved
test evaluation, model interpretability, and trusted local persistence.

Historical experiments evaluated five assets across 18 model-policy
combinations per asset. Rolling Ridge reduced reserved test RMSE
by approximately 8.56% for SPY against its validation-selected
EWMA benchmark.

Statistical baselines remained the selected approaches for three
of the five evaluated assets.

Generate a historical volatility forecast:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --model ridge
```

Run historical forecasting research:

```powershell
python scripts/run_volatility_forecast.py --symbol SPY --research
```

See [Machine Learning Documentation](docs/machine-learning.md)
for methodology, historical results, limitations, and usage.

All forecasts are intended for historical financial research.

### Machine Learning Verification

- 681 machine learning and CLI unit tests.
- 22 new PostgreSQL ML integration tests.
- 3,856 total passing unit tests.
- 136 total passing integration tests.
- 3,992 passing automated tests.
- 94.86% overall code coverage.
- 90 historical model-policy validation comparisons.
- Five reserved test-period experiments.
- Six successful model persistence round trips.
- Exact prediction reproduction after model serialization.
- 18,870 independently verified historical market observations.
