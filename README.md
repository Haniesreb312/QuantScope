
# QuantScope

### Quantitative Financial Analytics & Portfolio Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Tests](https://img.shields.io/badge/tests-176%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-99.61%25-brightgreen)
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

The financial data engineering and relational database layers
have been implemented and tested using five years of historical
market data across 15 financial assets.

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

#### Quality Assurance

- Automated unit and integration tests
- Synthetic financial test fixtures
- Mocked external provider tests
- Actual PostgreSQL transaction rollback tests
- Financial constraint enforcement tests
- Revised-price update verification
- Cross-platform continuous integration configuration
- Automated linting and formatting checks
- Minimum 90% code coverage requirement

## Engineering Benchmarks

Local development benchmark, December 5, 2026.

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
| Unique trading sessions | 1,258 |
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

### Automated Testing

| Metric | Result |
|---|---:|
| Unit tests | 144 passed |
| PostgreSQL integration tests | 32 passed |
| Total automated tests | 176 passed |
| Measured code coverage | 99.61% |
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
    G --> I[Quantitative Analytics - Planned]
    I --> J[Portfolio and Risk Engine - Planned]
    J --> K[FastAPI - Planned]
    K --> L[React Dashboard - Planned]
```

### Database Schemas

| Schema | Responsibility | Status |
|---|---|---|
| market | Asset metadata and historical observations | Implemented |
| portfolio | Portfolio holdings and allocations | Reserved |
| analytics | Financial metrics and model results | Reserved |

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

See [System Architecture](docs/architecture.md) for additional
implementation details and design decisions.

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
| Data processing | NumPy, Pandas, PyArrow |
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

- SciPy and Statsmodels financial analytics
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
- Docker Compose v2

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

## Testing

### Unit Tests

```bash
python -m pytest tests/unit -v
```

Generate a coverage report:

```bash
python -m pytest tests/unit --cov=quantscope --cov-report=term-missing --cov-fail-under=90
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

Run the complete test suite:

```bash
python -m pytest tests/unit tests/integration --cov=quantscope --cov-report=term-missing --cov-fail-under=90
```

Stop the temporary test database:

```bash
docker compose -f compose.test.yml down
```

Integration tests use synthetic financial observations and
a separate database on port 5435.

The test credentials are intentionally disposable and must
not be reused in development or production environments.

### Code Quality

```bash
ruff check src tests scripts migrations
ruff format --check src tests scripts migrations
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
|-- docs/
|-- migrations/
|-- .github/workflows/
|-- alembic.ini
|-- compose.yml
|-- compose.test.yml
|-- pyproject.toml
`-- requirements-dev.lock.txt
```

## Development Roadmap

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
- [ ] Financial return and risk analytics
- [ ] Portfolio construction and optimization
- [ ] Monte Carlo simulations
- [ ] Historical strategy backtesting
- [ ] Machine learning and volatility forecasting
- [ ] REST API development
- [ ] Interactive financial dashboard
- [ ] Public application deployment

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

Public deployment requires an appropriate market data provider,
suitable usage rights, and additional operational security.

The dependency snapshot records the local Windows development
environment and is not a fully portable dependency lockfile.

## Disclaimer

QuantScope is a financial research and analytics project.
It does not provide personalized investment advice, execute
real-money trades, or guarantee investment performance.

## Author

**Hani Esreb**

Master's Student in Data Science - TU Wien

[GitHub](https://github.com/Haniesreb312)

---

Developed as an independent quantitative finance and data
science engineering project.
