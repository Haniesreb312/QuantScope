# QuantScope

[Open the interactive demo](https://quantscope-demo.onrender.com) · The free service may take a minute to wake up.

[![QuantScope CI](https://github.com/Haniesreb312/QuantScope/actions/workflows/ci.yml/badge.svg)](https://github.com/Haniesreb312/QuantScope/actions/workflows/ci.yml)

QuantScope is a financial research dashboard for comparing assets, testing portfolio rules and evaluating volatility forecasts. A React and TypeScript client calls a Python FastAPI service backed by PostgreSQL.

![Overview with an adjusted price chart and the demo asset universe](docs/screenshots/overview.png)

**The public demo uses synthetic prices.** Its 15 ticker labels identify simulated series. The 19,560 observations follow weekdays, including exchange holidays. They do not represent actual returns. The separate local research setup can use historical observations you are authorized to use.

## Try a research question

How much does rebalancing cost? In **Strategy backtesting**, keep the assets and evaluation window fixed. Run the same strategy with zero and then ten basis points of transaction costs. Compare final wealth, turnover and maximum drawdown. Check the walk-forward table to see when each training window ends and when trades execute.

| Workspace | What to explore |
| --- | --- |
| [Market explorer](docs/screenshots/market.png) | Compare normalized prices and inspect Pearson or Spearman correlations. |
| [Portfolio optimizer](docs/screenshots/portfolio.png) | Change weight bounds and compare allocation with risk contribution. |
| [Monte Carlo](docs/screenshots/simulation.png) | Compare baseline and stress distributions using the same random seed. |
| Strategy backtesting | Evaluate execution delays, trading costs and benchmark-relative performance. |
| ML laboratory | Compare volatility forecasts, time-ordered validation results and feature importance. |

## Run the self-contained demo

From the repository root with Docker running, build and start the demo.

```sh
docker build -t quantscope-demo .
docker run --rm -p 127.0.0.1:10000:10000 quantscope-demo
```

Open [the dashboard](http://127.0.0.1:10000) after startup. The container creates its own temporary PostgreSQL database. No credentials, market data download or persistent volume are required. Stopping the container discards the demo database.

## Develop locally

Use Python 3.12, PostgreSQL 17 and Node.js 24. Follow the [database and ingestion instructions](docs/engineering-notes.md#getting-started) for local historical research. Start the API from the repository root with the Python environment activated.

```sh
python -m uvicorn quantscope.api.main:app --host 127.0.0.1 --port 8000
```

In another terminal run the following from the root.

```sh
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open [the development client](http://localhost:5173). The API exposes [interactive documentation](http://127.0.0.1:8000/docs) in development.

## Verification

```sh
python -m pytest tests/unit
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
```

CI runs Python tests on Windows and Linux, database integration tests on isolated PostgreSQL, and frontend tests with a production build. A separate pull request workflow builds and starts the demo container. See [frontend development](frontend/README.md) for OpenAPI checks.

## Technical references

[Architecture](docs/architecture.md) · [REST API](docs/api.md) · [OpenAPI](docs/openapi.json) · [Analytics](docs/analytics.md) · [Optimization](docs/portfolio.md) · [Simulation](docs/simulation.md) · [Backtesting](docs/backtesting.md) · [Machine learning](docs/machine-learning.md) · [Demo hosting](docs/demo.md)

Historical performance and simulated forecasts are uncertain. QuantScope is for education and research only.

Built by [Hani Esreb](https://github.com/Haniesreb312).
