# QuantScope System Architecture

## 1. Architectural Approach

QuantScope follows a modular monolith architecture with
separation between financial data engineering, quantitative
analytics, persistence, application services, and presentation.

This approach minimizes infrastructure complexity during early
development while preserving clear module boundaries.

The system currently implements financial data ingestion,
validation, Parquet persistence, PostgreSQL storage, quantitative
financial analytics, portfolio construction and constrained optimization,
Monte Carlo simulation, scenario analysis, and automated quality assurance.
Backtesting, machine learning, REST API, and frontend remain planned.

## 2. System Data Flow

```mermaid
flowchart TD
    A[External Financial Data Provider] --> B[Provider Interface]
    B --> C[Historical Data Retrieval]
    C --> D[Financial Normalization]
    D --> E[Data Validation]
    E --> F[Atomic Parquet Storage]
    F --> G[Round-Trip Verification]
    G --> H[Historical Dataset Discovery]
    H --> I[Transactional Database Loader]
    I --> J[Database Repository Layer]
    J --> K[PostgreSQL Market Schema]
    F --> L[Independent Integrity Verification]
    K --> L
    K --> M[Quantitative Analytics]
    M --> N[Portfolio Intelligence]
    K --> S[Monte Carlo Simulation Service]
    N --> S
    M --> T[Analytics CLI]
    N --> U[Portfolio CLI]
    S --> V[Simulation CLI]
    N -.-> W[Backtesting - Planned]
    M -.-> X[Machine Learning - Planned]
    M -.-> O[REST API - Planned]
    N -.-> O
    S -.-> O
    W -.-> O
    X -.-> O
    O -.-> P[Web Dashboard - Planned]
```

## 3. Implemented Components

### 3.1 Core

Centralized configuration, environment variable management,
application logging, and shared application settings.

Sensitive configuration is loaded from environment variables
or a private local .env file.

### 3.2 Ingestion

A provider-independent interface for historical market data
retrieval. The initial implementation uses Yahoo Finance.

External provider failures are handled through custom exceptions
and configurable retry behavior.

The historical date range follows an inclusive start date
and exclusive end date convention.

### 3.3 Validation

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

### 3.4 Parquet Storage

Normalized financial data is persisted as compressed Parquet
files organized by financial symbol and historical date range.

```text
data/processed/market/daily/
    AAPL/
        2020-01-01_2025-01-01.parquet
    MSFT/
        2020-01-01_2025-01-01.parquet
```

Atomic file replacement reduces the risk of incomplete writes.

Stored datasets are reloaded and compared against the original
DataFrame using strict round-trip equality.

## 4. Financial Data Contract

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

## 5. Relational Database Architecture

### 5.1 Infrastructure

PostgreSQL 17 serves as the primary relational database.

The development database runs in a Docker container with
persistent storage and a localhost-bound port.

| Property | Development Configuration |
|---|---|
| Container | quantscope-postgres |
| Database | quantscope |
| Host | 127.0.0.1 |
| Port | 5434 |
| PostgreSQL version | 17 |
| Storage | Persistent Docker volume |

Docker health checks verify database service availability.

### 5.2 Database Schemas

The database uses three application schemas:

| Schema | Responsibility | Status |
|---|---|---|
| market | Financial instruments and historical observations | Implemented |
| portfolio | Holdings, weights, and allocations | Reserved |
| analytics | Financial calculations and model results | Reserved |

The public schema contains the Alembic version table.

Portfolio and analytics tables will be introduced through
future migrations as their requirements are established.

### 5.3 Financial Asset Registry

Table: market.assets

| Column | PostgreSQL Type | Responsibility |
|---|---|---|
| asset_id | INTEGER | Identity primary key |
| symbol | VARCHAR(20) | Unique asset symbol |
| name | VARCHAR(200) | Asset name |
| asset_type | VARCHAR(50) | Financial instrument type |
| sector | VARCHAR(100) | Asset classification |
| currency | VARCHAR(3) | Currency code |
| created_at | TIMESTAMPTZ | Creation timestamp |
| updated_at | TIMESTAMPTZ | Metadata update timestamp |

Constraints:

- Primary key on asset_id
- Unique constraint on symbol
- Non-empty asset symbols
- Three-letter uppercase currency codes

### 5.4 Historical Financial Observations

Table: market.daily_prices

| Column | PostgreSQL Type |
|---|---|
| asset_id | INTEGER |
| trading_date | DATE |
| open | DOUBLE PRECISION |
| high | DOUBLE PRECISION |
| low | DOUBLE PRECISION |
| close | DOUBLE PRECISION |
| adjusted_close | DOUBLE PRECISION |
| volume | BIGINT |
| dividends | DOUBLE PRECISION |
| stock_splits | DOUBLE PRECISION |
| source | VARCHAR(50) |
| ingested_at | TIMESTAMPTZ |

The composite primary key consists of asset_id and trading_date.

A foreign key references market.assets.asset_id with
ON DELETE RESTRICT.

The current market schema stores one observation per asset
and trading date. It does not retain multiple provider versions
of the same historical observation.

### 5.5 Entity Relationships

```mermaid
erDiagram
    ASSETS ||--o{ DAILY_PRICES : has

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

### 5.6 Database Integrity Constraints

The market schema includes 14 CHECK constraints covering:

- Non-empty financial asset symbols
- Valid currency code formats
- Positive and finite financial prices
- Non-negative trading volume
- Non-negative and finite dividends
- Non-negative and finite stock splits
- Consistent high and low prices
- Valid opening and closing price relationships
- Non-empty data source identifiers

Database constraints provide an additional integrity boundary
beyond application-level validation.

### 5.7 Indexing Strategy

| Index | Purpose |
|---|---|
| pk_assets | Asset identity lookup |
| uq_assets_symbol | Unique symbol lookup |
| pk_daily_prices | Asset/date lookup and uniqueness |
| ix_daily_prices_trading_date | Cross-asset historical date queries |

The indexing strategy supports anticipated historical market
queries while minimizing unnecessary indexes.

Additional indexes will be introduced based on measured query
performance and application requirements.

## 6. Database Connectivity

SQLAlchemy manages database connections and ORM models.

Psycopg provides PostgreSQL driver functionality.

### 6.1 Connection Pool Configuration

| Setting | Value |
|---|---:|
| Pool size | 5 |
| Maximum overflow | 10 |
| Pool timeout | 30 seconds |
| Pool recycle | 1,800 seconds |
| Connection timeout | 10 seconds |
| Connection pre-ping | Enabled |
| SQL echo logging | Disabled |
| SQL parameter hiding | Enabled |

The application initializes its database engine lazily and
reuses the cached engine.

Database connectivity is verified using SELECT 1.

### 6.2 Transaction Management

Database operations use a managed session context.

```mermaid
flowchart TD
    A[Open Session] --> B[Execute Database Operations]
    B --> C{Successful?}
    C -->|Yes| D[Commit]
    C -->|No| E[Rollback]
    D --> F[Close Session]
    E --> F
```

Repository operations do not independently commit transactions.

Transaction ownership remains with the calling service through
the session management layer.

## 7. Database Migrations

Alembic manages version-controlled database schema changes.

Initial migration:

```text
Revision: 0001
Description: Create initial market database
```

The initial migration creates:

- market schema
- portfolio schema
- analytics schema
- market.assets table
- market.daily_prices table
- Associated indexes and constraints

Migration verification includes:

- Offline SQL compilation
- Successful migration application
- Migration history verification
- ORM/database schema consistency checks
- Successful downgrade before financial data loading
- Successful schema restoration

Standard migration commands:

```bash
python -m alembic upgrade head
python -m alembic current
python -m alembic check
```

Migration downgrades may destroy stored data and should not be
executed against populated databases without appropriate backups.

## 8. Historical Database Loading

### 8.1 Dataset Discovery

The loader selects Parquet files matching the exact requested
financial symbol and historical date-range filename.

Overlapping historical datasets are not automatically included.

This prevents accidental loading of multiple overlapping files.

### 8.2 Loading Pipeline

```mermaid
flowchart TD
    A[Requested Asset Universe and Date Range] --> B[Discover Exact Parquet Files]
    B --> C[Open Database Transaction]
    C --> D[Upsert Asset Registry]
    D --> E[Read and Validate Dataset]
    E --> F[Verify Symbol, Currency and Date Range]
    F --> G[Convert Financial Records]
    G --> H[Execute Batch Upserts]
    H --> I{More Assets?}
    I -->|Yes| E
    I -->|No| J[Collect Loading Statistics]
    J --> K[Commit Transaction]
```

The entire loading operation executes within one transaction.

If an asset fails during processing, previously executed
operations within the same transaction are rolled back.

### 8.3 Batch Processing

The default batch size is 1,000 observations.

Financial records are converted into Python-native values
before being submitted through SQLAlchemy.

Trading dates are stored as PostgreSQL DATE values.

Financial prices are stored as double-precision floating-point
values, consistent with the initial historical data contract.

### 8.4 Conditional Upserts

Historical observations use PostgreSQL conflict handling.

```mermaid
flowchart TD
    A[Incoming Financial Observation] --> B{Primary Key Exists?}
    B -->|No| C[Insert Record]
    B -->|Yes| D{Values Changed?}
    D -->|Yes| E[Update Record]
    D -->|No| F[Skip Update]
```

The repository uses IS DISTINCT FROM comparisons to determine
whether stored values differ from incoming values.

Unchanged records retain their original ingestion timestamp.

Changed observations receive an updated ingestion timestamp.

Asset metadata is updated conditionally using the same principle.

The current loader registers the full supported asset universe,
including when historical data is loaded for a subset of assets.

### 8.5 Idempotency

Repeated execution with identical financial datasets does not
create duplicates or unnecessarily update existing observations.

Verified local benchmark:

| Metric | First Full Load | Repeated Full Load |
|---|---:|---:|
| Processed observations | 18,870 | 18,870 |
| Affected observations | 15,096 | 0 |
| Unchanged observations | 3,774 | 18,870 |
| Final observation count | 18,870 | 18,870 |

The first full execution followed a three-asset loading experiment.

## 9. Independent Data Integrity Verification

Database integrity is verified separately from the loader.

The verification script:

1. Reads original Parquet datasets directly.
2. Retrieves stored observations using independent SQL queries.
3. Normalizes date representations.
4. Sorts observations by symbol and trading date.
5. Checks duplicate observation keys.
6. Compares every selected financial value exactly.
7. Verifies asset metadata against the supported universe.
8. Returns a non-zero exit code on verification failure.

Verification runs inside a read-only, repeatable-read transaction.

### Verified Results

| Metric | Result |
|---|---:|
| Financial assets verified | 15 |
| Historical observations verified | 18,870 |
| Numerical columns compared | 8 |
| Numerical values compared | 150,960 |
| Numerical discrepancies | 0 |
| Duplicate observations | 0 |
| Orphaned foreign keys | 0 |

All supported assets contain observations for the same 1,258
trading dates represented in the local historical dataset.

Verification establishes local transfer integrity rather than
independent accuracy of external market data.

## 10. Quantitative Analytics and Research Layers

The implemented financial research layers provide:

- Simple and logarithmic returns
- Cumulative returns
- Annualized returns and volatility
- Sharpe and Sortino ratios
- Maximum drawdown
- Value at Risk
- Expected Shortfall
- Correlation and covariance analysis
- Portfolio optimization
- Monte Carlo simulations and hypothetical scenario analysis

Historical strategy backtesting and machine learning volatility
forecasting remain planned. Financial assumptions and calculation
conventions are documented and tested in the implemented layers.

## 11. Planned Application Layer

FastAPI will expose versioned REST endpoints.

React and TypeScript will provide a responsive web application
for market exploration, portfolio construction, financial
analytics, and interactive visualizations.

Application development will build on the existing database
and financial analytics service layers.

## 12. Quality Assurance

### 12.1 Unit Testing

The project uses automated unit tests, synthetic financial
fixtures, mocked external providers, temporary storage
directories, code coverage, and static linting.

Unit tests do not require a running PostgreSQL server or live
market data access.

### 12.2 Integration Testing

Integration tests execute actual SQL against a dedicated
PostgreSQL test database.

| Property | Development | Integration Testing |
|---|---|---|
| Database | quantscope | quantscope_test |
| Host port | 5434 | 5435 |
| Storage | Persistent | Temporary |
| Dataset | Historical market data | Synthetic records |

The test database uses an independent Docker configuration.

Integration fixtures require an explicit test database URL
and verify database identity before destructive cleanup.

Integration tests cover:

- Alembic migration verification
- Asset registration
- Asset metadata updates
- Financial observation insertion
- Idempotency
- Revised historical data updates
- Ingestion timestamp preservation
- Primary and foreign key enforcement
- Invalid financial data rejection
- NaN and infinity rejection
- Transaction rollback
- Batch failure rollback
- Full loader transaction atomicity
- Historical analytics and portfolio optimization
- Monte Carlo models, holding strategies, and scenario transformations
- Seed replay and database record preservation

### 12.3 Testing Results

Latest local development results, December 9, 2026:

| Metric | Result |
|---|---:|
| Unit tests | 2,069 passed |
| Integration tests | 98 passed |
| Total tests | 2,167 passed |
| Simulation-specific tests | 916 passed |
| Combined test execution | 67.90 seconds |
| Measured code coverage | 96.60% |
| Minimum required coverage | 90% |

The development database was independently verified after
integration testing.

All 18,870 historical observations remained unchanged.

### 12.4 Continuous Integration

The GitHub Actions workflow is configured to execute:

- Windows unit tests
- Linux unit tests
- Dependency compatibility verification
- Ruff linting and formatting checks
- PostgreSQL integration tests on Linux
- Alembic schema consistency checks
- Combined regression tests and coverage enforcement

Integration infrastructure is provisioned independently
inside the CI environment.

## 13. Security and Data Governance

- Credentials are stored outside version control.
- Downloaded financial datasets are not committed.
- Database ports are bound to localhost in local Docker setups.
- External provider requests use configurable timeouts.
- SQL parameter logging is restricted.
- Database configuration and connection errors are sanitized.
- Integration testing uses disposable credentials.
- Integration tests verify test database identity.
- Financial data redistribution requires appropriate rights.
- Public deployment requires additional authentication,
  authorization, and operational security controls.

## 14. Current Limitations

- Initial universe contains 15 USD-denominated assets.
- Trading calendar completeness is not independently verified.
- Historical prices are not reconciled against a second provider.
- The current schema stores one observation per asset and date.
- Historical revisions do not retain a complete revision history.
- Financial prices use double-precision floating-point storage.
- Backtesting and machine learning forecasting are not yet implemented.
- Simulation models assume stationary calibration parameters and independent return vectors across periods.
- Simulation excludes transaction costs, taxes, and currency conversion.
- Public API concurrency and serialization controls remain planned.
- Portfolio and analytics schemas are currently reserved.
- REST API and frontend functionality are not yet implemented.
- Public deployment data licensing remains unresolved.
- The dependency snapshot is specific to local development.

## 15. Development Milestones

### Day 1 - Financial Data Engineering

December 5, 2026:

- Modular financial market ingestion pipeline
- 15 financial assets successfully ingested
- 18,870 historical daily observations
- Validated and compressed Parquet datasets
- 68 automated unit tests passed

### Day 2 - Relational Database Engineering

December 5, 2026:

- Containerized PostgreSQL infrastructure
- SQLAlchemy database models and repositories
- Version-controlled Alembic migrations
- Transactional historical data loading
- Conditional PostgreSQL upserts
- 18,870 financial observations persisted
- Zero numerical discrepancies against source datasets
- 144 unit tests passed
- 32 PostgreSQL integration tests passed
- 99.61% measured code coverage
- Independent development and test databases

### Day 3 - Quantitative Financial Analytics

December 6, 2026 (completed):

- Financial return calculations
- Risk and volatility metrics
- Drawdown analysis
- Risk-adjusted performance measurements
- Covariance and correlation analysis
- Statistical validation and automated testing
- 685 unit tests and 50 integration tests passed
- 99.04% combined code coverage

### Day 4 - Portfolio Intelligence

December 7, 2026 (completed):

- Constrained portfolio optimization, efficient frontier, and risk contributions
- 1,183 unit tests and 68 integration tests passed
- 97.47% combined code coverage

### Day 5 - Monte Carlo Simulation

December 9, 2026 (local verification completed):

- Correlated GBM and joint historical bootstrap
- Portfolio wealth simulation, probabilistic risk, and hypothetical scenarios
- Unified simulation service and CLI
- 886 new unit tests and 30 new PostgreSQL integration tests
- 2,167 total passing tests and 96.60% combined code coverage
- No new database migrations or discrepancies in the historical market data
- GitHub CI and feature-branch merge pending at this checkpoint

## 16. Quantitative Analytics Layer

The quantitative analytics layer consumes historical market
data and produces financial statistics, time series, and
asset dependence matrices.

```mermaid
flowchart TD
    A[Market Data Provider] --> B[Validation and Parquet Storage]
    B --> C[PostgreSQL Market Schema]
    C --> D[Historical Market Data Retrieval]
    D --> E[Financial Input Validation]
    E --> F[Aligned Price Matrix]

    F --> G[Returns Engine]
    F --> H[Drawdown Engine]

    G --> I[Performance Engine]
    G --> J[Risk Engine]
    G --> K[Tail Risk Engine]
    G --> L[Dependence Engine]

    F --> M[Unified Analytics Service]
    G --> M
    H --> M
    I --> M
    J --> M
    K --> M
    L --> M

    M --> N[Structured Analytics Result]
    N --> O[Command-Line Interface]
    N --> P[Portfolio Intelligence]
    N -.-> Q[Future FastAPI Layer]
    Q -.-> R[Future React Dashboard]
```

### Design Principles

- Database-independent numerical functions.
- Explicit financial calculation conventions.
- Reusable domain-specific exceptions.
- Labeled asset alignment.
- Strict handling of missing observations.
- Configurable analytical assumptions.
- Separation of calculations and presentation.
- Independent mathematical verification.
- Isolated PostgreSQL integration testing.

The analytics service currently performs calculations on
demand rather than persisting analytical results.

The existing analytics and portfolio PostgreSQL schemas
remain reserved for future persistence requirements.

No additional database migrations were required for this
development phase.

### Future Extensions

Portfolio construction, allocation constraints, expected return estimation,
numerical optimization, and efficient frontier generation have been
implemented. The next planned research extension is historical strategy
backtesting, followed by machine learning volatility forecasting.

See [Analytics Methodology](analytics.md) for detailed
financial definitions and current limitations.

## 17. Portfolio Intelligence Layer

The portfolio intelligence layer extends the quantitative financial
analytics engine with portfolio construction, constrained optimization,
historical performance analysis, and risk decomposition.

```mermaid
flowchart TD
    A[Market Schema] --> B[Historical Market Data Retrieval]
    B --> C[Quantitative Analytics Engine]
    C --> D[Expected Return Estimation]
    C --> E[Annualized Covariance Matrix]
    F[Portfolio Configuration] --> G[Portfolio Intelligence Service]
    D --> G
    E --> G
    G --> H[Portfolio Construction]
    G --> I[Constrained Optimization]
    G --> J[Efficient Frontier]
    H --> K[Historical Performance]
    I --> K
    H --> L[Risk Decomposition]
    I --> L
    K --> M[Structured Portfolio Results]
    L --> M
    J --> M
    M --> N[Portfolio CLI]
    M --> O[Monte Carlo Simulation]
    M -.-> P[Future Backtesting Engine]
    M -.-> Q[Future FastAPI Backend]
    Q -.-> R[Future React Dashboard]
```

### Architectural Responsibilities

The portfolio layer is organized into independent modules for:

- Portfolio validation and domain-specific exceptions.
- Allocation constraints and feasibility checks.
- Equal-weight and custom-weight portfolio construction.
- Expected return estimation.
- Historical portfolio returns and investment growth.
- Portfolio-level financial performance.
- Constrained numerical optimization.
- Efficient frontier generation.
- Portfolio risk decomposition.
- Unified application-level portfolio analysis.

### Design Principles

The portfolio intelligence layer follows the existing architectural
principles of QuantScope:

- Separation of financial calculations and presentation.
- Reuse of the established quantitative analytics engine.
- Explicit numerical and financial validation.
- Label-based alignment of asset weights and covariance matrices.
- Configurable financial and allocation assumptions.
- Deterministic calculations for fixed historical inputs.
- Explicit handling of infeasible optimization problems.
- Independent validation of numerical solver results.
- Structured application-level result objects.
- Isolated database integration testing.

### Persistence Strategy

Portfolio calculations currently execute on demand.

The existing market schema supplies historical financial observations.
The portfolio and analytics schemas remain available for future
persistent configurations and analytical results.

No additional database migration is required for the portfolio layer.

### Application Integration

The unified portfolio service provides a reusable interface for
future API endpoints and frontend visualizations.

Expected return estimation, historical performance, optimization,
efficient frontiers, and risk decomposition can be accessed without
duplicating financial calculations in the application layer.

Frontier generation can be disabled when it is not required,
reducing unnecessary computational work.

### Testing and Verification

The portfolio development phase introduced 498 unit tests and
18 PostgreSQL integration tests.

At the completed Day 4 checkpoint, QuantScope contained 1,251 passing automated tests
with 97.47% combined code coverage.

Historical market database integrity was independently verified
following integration testing.

### Future Extensions

The portfolio layer already supports Monte Carlo portfolio simulation.
It will also provide foundational functionality for:
- Historical strategy backtesting.
- Chronological portfolio reoptimization.
- Transaction cost modeling.
- Machine learning-assisted financial estimation.
- Interactive portfolio visualization.
- Persistent portfolio configurations.

See [Portfolio Construction and Optimization](portfolio.md)
for detailed mathematical methodology, usage examples, benchmarks,
verification procedures, and implementation limitations.

## 18. Monte Carlo Simulation Architecture

The simulation subsystem builds upon the existing financial analytics,
portfolio optimization, and PostgreSQL market data services.

It introduces no new database tables and performs simulation
calculations entirely in memory.

```mermaid
flowchart TD
    A[PostgreSQL Market Data] --> B[Historical Price Matrix]
    C[External Price DataFrame] --> D[Input Validation]
    B --> D

    D --> E[Portfolio Allocation]
    D --> F[Model Calibration]

    E --> G[Equal or Custom Weights]
    E --> H[Constrained Optimization]

    F --> I[Multivariate GBM]
    F --> J[Historical Bootstrap]

    I --> K[Scenario Transformation]
    J --> K

    K --> L[Batched Return Generation]

    G --> M[Portfolio Wealth Engine]
    H --> M
    L --> M

    M --> N[Constant Weight]
    M --> O[Buy and Hold]

    N --> P[Portfolio Wealth Paths]
    O --> P

    P --> Q[Distributional Statistics]
    P --> R[Financial Risk Analytics]

    Q --> S[Simulation Result]
    R --> S

    S --> T[Command Line Interface]
    S -.-> U[Planned FastAPI Backend]
    U -.-> V[Planned React Dashboard]
```

### Data Flow

1. Retrieve aligned historical market prices from PostgreSQL or
   accept an externally supplied price DataFrame.
2. Validate prices, asset identifiers, simulation configuration,
   and computational workload.
3. Resolve equal, custom, or optimized portfolio weights.
4. Calibrate the selected stochastic or empirical return model.
5. Apply optional hypothetical market scenario transformations.
6. Generate correlated asset return batches using a dedicated
   NumPy random generator.
7. Compound portfolio wealth according to the selected holding strategy.
8. Aggregate terminal distributions, percentile bands, probabilities,
   and path-dependent financial risk.
9. Return a structured simulation result.

### Architectural Decisions

- Historical data retrieval and simulation calculations are separated.
- Both return models share a common gross-return batch representation.
- Portfolio compounding is independent of the selected return model.
- Statistical analysis is independent of model generation.
- Simulation configuration is separated from portfolio optimization
  configuration.
- Asset ordering is preserved throughout the analytical pipeline.
- Random generator state is explicitly managed.
- Simulation workloads are bounded through configurable resource limits.
- Numerical failures are surfaced through domain-specific exceptions.
- Generated wealth paths are retained in memory rather than persisted
  to the market database.

### Database Boundaries

The simulation service consumes the existing market data schema.

No new Alembic revisions are required.

PostgreSQL integration tests use an isolated disposable test database
with synthetic market observations. The development database is
independently reconciled against the original historical Parquet data.

### Future API Integration

The unified simulation service provides a reusable entry point for
the planned FastAPI backend.

The API layer will be responsible for:

- Request and response schema validation.
- JSON-compatible serialization of NumPy and pandas results.
- Handling undefined financial statistics.
- Limiting the amount of simulation data returned to clients.
- Aggregate concurrency and computational resource controls.
- Appropriate error classification and HTTP status codes.
- Request cancellation, execution limits, and observability.
- Data licensing and deployment restrictions.

The frontend will consume portfolio summaries, wealth percentile
bands, risk metrics, and selected simulation outputs rather than
requiring transmission of every simulated wealth path.

See [Monte Carlo simulation documentation](simulation.md)
for additional mathematical and operational details.