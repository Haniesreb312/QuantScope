 # QuantScope REST API

## Overview

QuantScope provides a versioned REST API for historical financial
analytics, portfolio optimization, Monte Carlo simulation,
chronological backtesting and volatility forecasting research.

The API uses FastAPI, Pydantic, SQLAlchemy and PostgreSQL.
Financial calculations are performed by the existing quantitative
engines.

## Local development

Start PostgreSQL:

```powershell
docker compose up -d --wait
```

Start the API:

```powershell
python -m uvicorn quantscope.api.main:app --host 127.0.0.1 --port 8000
```

Interactive documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- OpenAPI: http://127.0.0.1:8000/openapi.json

The exported API contract is available in `docs/openapi.json`.

## Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | Application liveness |
| GET | /ready | Database readiness |
| GET | /api/v1/assets | Asset metadata |
| GET | /api/v1/assets/{symbol} | Individual asset details |
| GET | /api/v1/market/prices | Historical daily prices |
| POST | /api/v1/analytics | Performance and risk analytics |
| POST | /api/v1/portfolio/optimize | Portfolio construction |
| POST | /api/v1/simulation | Monte Carlo simulation |
| POST | /api/v1/backtesting | Historical strategy evaluation |
| POST | /api/v1/ml/forecast | Volatility forecasting |
| POST | /api/v1/ml/research | Historical model evaluation |
| POST | /api/v1/ml/importance | Model interpretation |

## Historical data

The initial development dataset contains 15 supported assets
and 18,870 daily historical observations, covering January 2,
2020, through December 31, 2024.

This is a historical research dataset, not a live market feed.

Date boundaries are inclusive at the start and exclusive
at the end.

Example analytics request:

```json
{
  "symbols": ["SPY", "AAPL"],
  "start": "2020-01-01",
  "end": "2025-01-01"
}
```

## Financial conventions

- Returns and volatility are expressed as decimal values.
- A value of 0.10 represents 10 percent.
- Portfolio weights are decimal fractions.
- Default annualization uses 252 trading periods.
- The initial asset universe is USD-denominated.
- Raw and adjusted closing prices are supported.
- Undefined optional numerical measurements use null.

## Portfolio optimization

Supported construction methods:

- equal_weight
- custom_weight
- minimum_variance
- maximum_sharpe
- target_return

The portfolio API supports long-only constraints, historical
expected returns, capital allocations, risk contributions,
diversification measures and optional efficient frontiers.

In-sample optimization results do not establish independent
out-of-sample performance.

## Monte Carlo simulation

Supported methods:

- Geometric Brownian motion
- Historical bootstrap

The API provides wealth percentile trajectories, terminal wealth
histograms, loss probabilities and hypothetical risk measurements.

Random seeds accept safe JavaScript integers or unsigned 64-bit
decimal strings. Effective seeds are returned as strings to
preserve exact numerical representation.

Simulated outcomes depend on historical calibration and model
assumptions and are not guaranteed future results.

## Historical backtesting

The backtesting engine supports chronological allocation decisions,
rolling and expanding estimation windows, transaction costs,
execution delays and benchmark comparisons.

Detailed allocation, transaction and walk-forward diagnostics
are available through the include_details request parameter.

Maximum-Sharpe optimization can explicitly enable a
minimum-variance fallback for supported infeasibility conditions.

Infeasible target returns are rejected rather than silently
replaced with another investment objective.

## Machine learning

Six forecasting models are supported:

- Historical volatility
- Historical mean
- Exponentially weighted moving average
- Ridge regression
- Random forest
- Gradient boosting

The research endpoint evaluates 18 model-policy candidates
across fixed, expanding and rolling training policies.

Model selection uses validation RMSE. The reserved historical
test period is evaluated separately.

Feature interpretation uses a fixed model trained before the
validation partition. Permutation importance is calculated on
validation observations rather than reserved test observations.

Feature importance measures model dependence and does not
establish causality.

## Standardized errors

All API errors follow a consistent structure:

```json
{
  "error": {
    "code": "validation_error",
    "message": "A sanitized error description.",
    "details": []
  }
}
```

| HTTP status | Meaning |
| --- | --- |
| 404 | Resource or historical data unavailable |
| 422 | Invalid parameters or unsupported workload |
| 429 | Computational service temporarily busy |
| 500 | Unexpected internal error |
| 503 | Database unavailable |

Private database connection information and underlying internal
exception details are not returned to clients.

## Resource protection

Default limits:

| Configuration | Default |
| --- | --- |
| Maximum assets | 15 |
| Maximum historical range | 3660 calendar days |
| Maximum simulation paths | 10000 |
| Maximum simulation horizon | 252 periods |
| Concurrent expensive calculations | 1 |

Additional workload limits apply to individual financial engines.

The computational limiter is application-local. Multi-worker
and multi-instance deployments require additional coordination.

HTTP GZip compression is enabled for eligible responses of
at least 1000 bytes.

CORS uses explicit configured origins.

## Testing

The project uses deterministic unit tests, numerical reconciliation,
isolated PostgreSQL integration tests and GitHub Actions.

Integration tests use a separate disposable PostgreSQL database
and independently validate its identity before destructive cleanup.

Integration fixtures must never target the permanent development
database.

GitHub Actions executes unit tests on Ubuntu and Windows,
PostgreSQL integration tests and coverage verification.

## Deployment considerations

QuantScope is intended for historical financial research and
educational demonstrations.

Public deployment requires appropriate data redistribution rights,
HTTPS, request-size restrictions, infrastructure rate limiting,
resource budgets and production security configuration.

The computational limiter is not a distributed rate limiter
or an authentication mechanism.

Historical results, simulations and statistical forecasts
are not investment recommendations.
