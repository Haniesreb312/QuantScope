# QuantScope

### Quantitative Financial Analytics & Portfolio Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Tests](https://img.shields.io/badge/tests-735%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-99.04%25-brightgreen)
![CI](https://github.com/Haniesreb312/QuantScope/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/status-active%20development-orange)

## Overview

QuantScope is an end-to-end quantitative financial analytics
platform designed to support financial market research, portfolio
analysis, statistical risk modelling, portfolio optimization,
and investment strategy evaluation.

The project combines financial mathematics, data engineering,
statistical modelling, machine learning, and full-stack software
development within a modular and testable architecture.

## Development Status

QuantScope is currently in active development.

The financial data engineering, PostgreSQL database, and
quantitative financial analytics layers have been implemented
and tested using five years of historical market data across
15 financial assets.

The current analytics engine calculates 16 financial metrics
per asset, generates 11 analytical DataFrames, and provides
a reusable foundation for portfolio construction, numerical
optimization, and future API development.

### Implemented Features

#### Financial Data Engineering

- Modular financial data provider architecture
- Historical market data ingestion
- Automated provider retry mechanism
- Financial data normalization
- OHLC and corporate action validation
- Exchange-local trading date preservation
- Atomic Parquet file persistence
- Strict serialization integrity verification
- Centralized configuration and structured logging

#### Database Engineering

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

#### Quantitative Financial Analytics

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

#### Financial Risk Analytics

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

#### Financial Dependence and Portfolio Risk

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

#### Unified Analytics Service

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

#### Quality Assurance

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
- Cross-platform continuous integration configuration
- Automated linting and formatting checks
- Minimum 90% code coverage requirement

## Engineering Benchmarks

The following benchmarks represent observed local development
results from December 5-6, 2026.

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
| Database schemas | 3 |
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

The first full loading execution followed an initial
three-asset loading experiment.

| Metric | First full load | Repeated load |
|---|---:|---:|
| Processed observations | 18,870 | 18,870 |
| Inserted or updated | 15,096 | 0 |
| Unchanged observations | 3,774 | 18,870 |
| Final database records | 18,870 | 18,870 |
| Execution time | 7.53 s | 6.19 s |

Repeated loading produces no duplicate records or unnecessary
updates to unchanged observations.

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

The following results were calculated from adjusted closing
prices between January 2, 2020, and December 31, 2024.

The annual risk-free rate is assumed to be zero, and
annualization uses 252 trading observations per year.

| Asset | Annualized Return | Annualized Volatility | Sharpe Ratio | Maximum Drawdown |
|---|---:|---:|---:|---:|
| NVDA | 86.65% | 53.88% | 1.4265 | -66.34% |
| AAPL | 28.11% | 31.68% | 0.9404 | -31.43% |
| MSFT | 22.43% | 30.50% | 0.8162 | -37.15% |
| QQQ | 19.57% | 25.65% | 0.8257 | -35.12% |
| SPY | 14.28% | 21.00% | 0.7412 | -33.72% |
| GLD | 10.99% | 15.53% | 0.7493 | -22.00% |
| TLT | -6.26% | 17.96% | -0.2704 | -48.35% |

These results are historical analytical observations and
should not be interpreted as forecasts or investment
recommendations.

### Historical Tail Risk Example

Daily historical Value at Risk and Expected Shortfall at
a 95% confidence level.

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

VaR and Expected Shortfall are statistical estimates rather
than guarantees of maximum future losses.

### Portfolio Diversification Benchmark

An equal-weight portfolio containing all 15 supported assets
was evaluated using the historical annualized covariance
matrix.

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

Portfolio volatility was independently verified using the
standard deviation of the corresponding weighted return
series.

The calculation assumes constant portfolio weights at each
return observation and excludes transaction costs.

It is not a buy-and-hold portfolio or a complete investment
strategy backtest.

### Automated Testing

Local verification on December 6, 2026.

| Metric | Result |
|---|---:|
| Foundation and database unit tests | 144 passed |
| Quantitative analytics unit tests | 541 passed |
| Total unit tests | 685 passed |
| Database and loader integration tests | 32 passed |
| Analytics integration tests | 18 passed |
| Total PostgreSQL integration tests | 50 passed |
| Total automated tests | 735 passed |
| Combined statement and branch coverage | 99.04% |
| Complete test execution time | 16.02 seconds |
| Numerical values verified | 150,960 |
| Numerical discrepancies | 0 |

All benchmarks represent local development results.

Execution times depend on hardware, network conditions,
provider availability, database state, and caching.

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
    S --> T[Command-Line Interface]
    S -.-> U[Portfolio Optimization - Planned]
    U -.-> V[Monte Carlo Simulation - Planned]
    U -.-> W[Strategy Backtesting - Planned]
    S -.-> X[Machine Learning - Planned]
    S -.-> Y[FastAPI - Planned]
    U -.-> Y
    V -.-> Y
    W -.-> Y
    X -.-> Y
    Y -.-> Z[React Dashboard - Planned]
```

### Database Schemas

| Schema | Responsibility | Status |
|---|---|---|
| market | Asset metadata and historical observations | Implemented |
| portfolio | Portfolio holdings and allocations | Reserved |
| analytics | Persisted financial metrics and model results | Reserved |

The quantitative analytics engine currently calculates
financial results on demand.

Additional persistence tables will be introduced when required
by future portfolio and analytical workflows.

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

See [System Architecture](docs/architecture.md) for additional
implementation details and design decisions.

See [Analytics Methodology](docs/analytics.md) for mathematical
definitions, statistical assumptions, implementation conventions,
and financial calculation limitations.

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
| Financial data analysis | Pandas |
| Statistical distributions | SciPy |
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

### Planned

- SciPy numerical portfolio optimization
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

Ensure POSTGRES_PASSWORD and the password in
QUANTSCOPE_DATABASE_URL are consistent.

Never commit the private .env file.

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

Database migrations are version-controlled and should be used
instead of manually creating application tables.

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

Historical datasets are stored locally under data/processed/.

### Load Historical Data into PostgreSQL

```bash
python scripts/load_market_database.py --start 2020-01-01 --end 2025-01-01
```

Load selected assets:

```bash
python scripts/load_market_database.py --symbols AAPL MSFT SPY --start 2020-01-01 --end 2025-01-01
```

Only datasets matching the requested date-range filenames are
loaded. Repeated execution does not produce duplicate records.

### Verify Database Integrity

```bash
python scripts/verify_database_integrity.py --start 2020-01-01 --end 2025-01-01
```

The verification script independently compares all supported
assets for the requested period against their original Parquet
datasets using a read-only database transaction.

## Running Quantitative Analytics

The historical analytics CLI requires a configured PostgreSQL
database containing the requested historical observations.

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

This configuration analyzes five selected assets using a
three-year historical period, a 3% annual risk-free rate,
99% tail risk confidence, and a hypothetical initial
investment of $25,000 per asset.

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

Financial calculations retain decimal precision internally.

Percentage conversion and rounding are performed by the
presentation layer.

Drawdown duration is measured in trading observations rather
than calendar days.

Tail risk measurements retain the daily frequency of the
historical input data.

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

These scripts compare calculated financial results against
mathematical identities and independent numerical calculations.

## Testing

### Unit Tests

```bash
python -m pytest tests/unit -v
```

Generate a coverage report:

```bash
python -m pytest tests/unit --cov=quantscope --cov-report=term-missing --cov-fail-under=90
```

Execute only the analytics unit tests in PowerShell:

```powershell
python -m pytest tests/unit -k analytics -v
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

Integration tests use synthetic financial observations and
a separate database on port 5435.

The test credentials are intentionally disposable and must
not be reused in development or production environments.

Automated tests do not require live market data downloads.

### Code Quality

```bash
ruff check src tests scripts migrations
ruff format --check src tests scripts migrations
python -m pip check
```

### Continuous Integration

The GitHub Actions workflow is configured to perform:

- Linux and Windows unit testing
- Dependency compatibility verification
- Ruff linting and formatting checks
- PostgreSQL integration testing on Linux
- Alembic migration verification
- Minimum 90% code coverage enforcement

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
|   |-- simulation/
|   |-- backtesting/
|   |-- ml/
|   `-- api/
|-- frontend/
|-- data/
|-- tests/
|   |-- unit/
|   `-- integration/
|-- notebooks/
|-- scripts/
|   |-- ingest_market_data.py
|   |-- load_market_database.py
|   |-- run_analytics.py
|   |-- verify_analytics_data.py
|   |-- verify_database.py
|   |-- verify_database_integrity.py
|   |-- verify_financial_returns.py
|   |-- verify_financial_performance.py
|   |-- verify_financial_risk.py
|   `-- verify_financial_dependence.py
|-- docs/
|   |-- architecture.md
|   `-- analytics.md
|-- migrations/
|-- .github/workflows/
|-- alembic.ini
|-- compose.yml
|-- compose.test.yml
|-- pyproject.toml
`-- requirements-dev.lock.txt
```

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

- [ ] Portfolio construction
- [ ] Portfolio weight and allocation constraints
- [ ] Expected return estimation
- [ ] Equal-weight portfolio strategy
- [ ] Minimum-variance portfolio optimization
- [ ] Maximum-Sharpe portfolio optimization
- [ ] Efficient frontier generation
- [ ] Portfolio risk contribution analysis

### Simulation and Backtesting

- [ ] Monte Carlo simulations
- [ ] Portfolio outcome distributions
- [ ] Historical strategy backtesting
- [ ] Portfolio rebalancing strategies
- [ ] Transaction cost modelling
- [ ] Benchmark comparison

### Machine Learning

- [ ] Financial feature engineering
- [ ] Time-series validation
- [ ] Volatility forecasting
- [ ] Model performance evaluation
- [ ] Model persistence

### Full-Stack Application

- [ ] FastAPI REST API
- [ ] API request and response validation
- [ ] Interactive React dashboard
- [ ] Historical market visualizations
- [ ] Financial risk visualizations
- [ ] Asset correlation heatmaps
- [ ] Interactive portfolio optimization
- [ ] Monte Carlo simulation interface
- [ ] Historical backtesting interface
- [ ] Production application deployment

## Data Sources and Limitations

The initial development provider uses Yahoo Finance through
the yfinance library for research and development purposes.

Downloaded financial datasets are excluded from version control.

The current historical universe contains 15 USD-denominated
financial instruments and covers five years of daily observations.

Database integrity verification confirms that persisted
financial observations match the local source datasets.
It does not establish independent market price accuracy.

Trading calendar completeness has not been independently
verified against an official exchange calendar.

Historical prices have not been reconciled against an
independent market data provider.

Financial and statistical limitations include:

- Historical performance does not predict future returns.
- Asset correlations may change across estimation periods.
- Annualized estimates depend on statistical assumptions.
- Normal distribution models may underestimate extreme risks.
- Parametric loss estimates may exceed economically feasible
  losses for an unleveraged investment.
- Historical tail risk estimates depend on sample size.
- Annualization from short historical periods may be misleading.
- The unified analytics service currently requires all
  mandatory financial metrics to be mathematically defined.
- Nearly constant returns and extreme floating-point inputs
  require additional numerical hardening.
- Missing observations are not silently interpolated.
- Missing trading sessions shared by every asset are not
  independently detected using an official exchange calendar.
- Transaction costs, taxes, and market impact are not included
  in the current analytics engine.
- Portfolio covariance calculations are not a complete
  investment strategy backtest.

Public deployment requires an appropriate market data provider,
suitable usage rights, and additional operational security.

The dependency snapshot records the local Windows development
environment and is not a fully portable dependency lockfile.

## Disclaimer

QuantScope is a financial research and analytics project.

It does not provide personalized investment advice, execute
real-money trades, or guarantee investment performance.

All financial calculations, historical analyses, risk estimates,
and future optimization results are intended for educational,
research, and software engineering purposes.

## Author

**Hani Esreb**

Master's Student in Data Science - TU Wien

[GitHub](https://github.com/Haniesreb312)

---

Developed as an independent quantitative finance and data
science engineering project.
