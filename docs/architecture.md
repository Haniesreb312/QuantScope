
# QuantScope System Architecture

## 1. Architectural Approach

QuantScope follows a modular monolith architecture with
separation between financial data engineering, quantitative
analytics, persistence, application services, and presentation.

This approach minimizes infrastructure complexity during early
development while preserving clear module boundaries.

## 2. Implemented Components

### Core

Centralized configuration, environment variable management,
application logging, and shared application settings.

### Ingestion

A provider-independent interface for historical market data
retrieval. The initial implementation uses Yahoo Finance.

External provider failures are handled through custom exceptions
and configurable retry behavior.

### Validation

Financial data integrity checks include:

- Required column verification
- Missing value detection
- Duplicate symbol/date detection
- Numerical data type validation
- Finite numerical values
- Positive financial prices
- OHLC consistency
- Non-negative integer trading volumes
- Corporate action validation
- Currency code validation
- Canonical trading date precision

### Storage

Normalized financial data is persisted as compressed Parquet
files organized by financial symbol and historical date range.

Atomic file replacement reduces the risk of incomplete writes.

Stored datasets are reloaded and compared against the original
DataFrame using strict round-trip equality.

## 3. Financial Data Contract

| Column | Canonical Type |
|---|---|
| symbol | String |
| date | datetime64[ms] |
| open | float64 |
| high | float64 |
| low | float64 |
| close | float64 |
| adjusted_close | float64 |
| volume | int64 |
| dividends | float64 |
| stock_splits | float64 |
| currency | String |
| source | String |

Trading dates represent exchange-local calendar dates and do
not contain intraday timestamps or timezone offsets.

The initial provider produces this schema. Additional explicit
type enforcement may be introduced for future providers.

## 4. Planned Database Architecture

PostgreSQL will serve as the primary application database.

Proposed schemas:

- market: asset metadata and historical observations
- portfolio: user portfolios, holdings, and allocations
- analytics: computed financial metrics and model results

Historical observations will use appropriate uniqueness
constraints and upsert operations to prevent duplicate records.

## 5. Planned Analytics Layer

The quantitative analytics engine will provide:

- Simple and logarithmic returns
- Cumulative returns
- Annualized returns and volatility
- Sharpe and Sortino ratios
- Maximum drawdown
- Value at Risk
- Expected Shortfall
- Correlation and covariance analysis
- Portfolio optimization
- Monte Carlo simulations
- Historical strategy backtesting

Financial assumptions and calculation conventions will be
documented and tested separately.

## 6. Planned Application Layer

FastAPI will expose versioned REST endpoints.

React and TypeScript will provide a responsive web application
for market exploration, portfolio construction, financial
analytics, and interactive visualizations.

## 7. Quality Assurance

The project uses automated unit tests, synthetic financial
fixtures, mocked external providers, temporary storage
directories, code coverage, and static linting.

Continuous integration will execute these checks on repository
changes without requiring live market data.

## 8. Security and Data Governance

- Credentials are stored outside version control.
- Downloaded financial datasets are not committed.
- External provider requests use configurable timeouts.
- Financial data redistribution requires appropriate rights.
- Public deployment requires additional authentication,
  authorization, and operational security controls.

## 9. Current Limitations

- Initial universe contains 15 USD-denominated assets.
- Trading calendar completeness is not independently verified.
- Historical prices are not reconciled against a second provider.
- The database and quantitative analytics layers are not yet
  implemented.
- Public deployment data licensing remains unresolved.

## 10. Development Milestone

December 5, 2026:

- 15 financial assets successfully ingested.
- 18,870 historical daily observations.
- 68 automated unit tests passed.
- 99% code coverage.
