
# QuantScope

### Quantitative Financial Analytics & Portfolio Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Tests](https://img.shields.io/badge/tests-68%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)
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

The initial financial data engineering layer has been implemented
and tested using five years of historical market data across
15 financial assets.

### Current Implementation

- Modular financial data provider architecture
- Historical market data ingestion
- Automated provider retry mechanism
- Financial data normalization
- OHLC and corporate action validation
- Exchange-local trading date preservation
- Atomic Parquet file persistence
- Strict serialization integrity verification
- Centralized application configuration
- Structured application logging
- Automated unit testing

### Initial Benchmark

Local development benchmark, December 5, 2026:

| Metric | Result |
|---|---:|
| Supported assets | 15 |
| Historical period | 2020–2024 |
| Daily records per asset | 1,258 |
| Total historical records | 18,870 |
| Successful ingestion rate | 100% |
| Pipeline execution time | 4.67 seconds |
| Parquet storage size | 0.9858 MiB |
| Automated unit tests | 68 |
| Code coverage | 99% |

Execution times depend on hardware, network conditions,
provider availability, and caching.

## Architecture

```mermaid
flowchart TD
    A[Financial Data Sources] --> B[Provider Interface]
    B --> C[Data Ingestion]
    C --> D[Normalization and Validation]
    D --> E[Parquet Storage]
    E --> F[PostgreSQL - Planned]
    F --> G[Quantitative Analytics - Planned]
    G --> H[FastAPI - Planned]
    H --> I[React Dashboard - Planned]
```

## Supported Financial Assets

| Category | Symbols |
|---|---|
| Equities | AAPL, MSFT, NVDA, GOOGL, AMZN, META |
| Financials | JPM, GS |
| Healthcare | JNJ |
| Energy | XOM |
| Equity ETFs | SPY, QQQ, IWM |
| Commodities | GLD |
| Fixed Income | TLT |

## Technology Stack

### Implemented

- Python
- NumPy
- Pandas
- PyArrow
- Pydantic
- Tenacity
- yfinance
- Pytest
- Ruff

### Planned

- PostgreSQL
- SQLAlchemy and Alembic
- SciPy and Statsmodels analytics
- Scikit-learn
- FastAPI
- React and TypeScript
- Tailwind CSS
- Plotly
- Docker

## Getting Started

### Prerequisites

- Python 3.12
- Git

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

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Create a local environment configuration using `.env.example`.

### Environment Verification

```bash
python scripts/verify_environment.py
```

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

### Testing

```bash
python -m pytest tests/unit -v
```

Generate a coverage report:

```bash
python -m pytest tests/unit --cov=quantscope --cov-report=term-missing
```

### Code Quality

```bash
ruff check src tests scripts
ruff format --check src tests scripts
```

## Project Structure

```text
QuantScope/
├── src/quantscope/
│   ├── core/
│   ├── ingestion/
│   ├── validation/
│   ├── transformation/
│   ├── database/
│   ├── analytics/
│   ├── portfolio/
│   ├── simulation/
│   ├── backtesting/
│   ├── ml/
│   └── api/
├── frontend/
├── data/
├── tests/
├── notebooks/
├── scripts/
├── docs/
├── migrations/
└── .github/workflows/
```

## Development Roadmap

- [x] Project foundation and architecture
- [x] Financial data ingestion
- [x] Data normalization and validation
- [x] Parquet persistence
- [x] Automated unit testing
- [ ] PostgreSQL database integration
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
Users are responsible for complying with applicable data provider
terms and licensing requirements.

Public deployment will require a suitable market data provider
and appropriate usage rights.

## Disclaimer

QuantScope is a financial research and analytics project.
It does not provide personalized investment advice, execute
real-money trades, or guarantee investment performance.

## Author

**Hani Esreb**

Master's Student in Data Science — TU Wien

[GitHub](https://github.com/Haniesreb312)

---

Developed as an independent quantitative finance and data
science engineering project.
