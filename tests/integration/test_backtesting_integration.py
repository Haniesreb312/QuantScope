"""PostgreSQL integration tests for historical portfolio backtesting."""

import json
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from quantscope.analytics.market_data import get_price_matrix
from quantscope.backtesting.config import BacktestConfig
from quantscope.backtesting.exceptions import BacktestDataError
from quantscope.backtesting.service import (
    BacktestResult,
    run_backtest,
    run_market_backtest,
)
from quantscope.portfolio.constraints import PortfolioConstraints

START = date(2024, 1, 1)
END = date(2025, 1, 1)

SYMBOLS = ["AAPL", "MSFT", "SPY"]

OBSERVATION_COUNT = 120


@pytest.fixture
def config():
    """Return a compact historical test configuration."""
    return BacktestConfig(
        initial_capital=100_000.0,
        lookback=30,
        min_training_observations=10,
        execution_delay=1,
        rebalance_frequency="monthly",
        transaction_cost_bps=10.0,
    )


@pytest.fixture
def market_prices(database_engine):
    """Populate only the isolated test database with synthetic prices."""
    generator = np.random.default_rng(42)

    returns = generator.normal(
        loc=[0.0007, 0.0005, 0.0003],
        scale=[0.015, 0.010, 0.008],
        size=(OBSERVATION_COUNT - 1, len(SYMBOLS)),
    )

    values = np.vstack(
        [
            np.ones((1, len(SYMBOLS))),
            np.cumprod(1.0 + returns, axis=0),
        ]
    )

    prices = pd.DataFrame(
        values * 100.0,
        index=pd.bdate_range(
            "2024-01-02",
            periods=OBSERVATION_COUNT,
        ),
        columns=SYMBOLS,
    )

    insert_asset = text(
        """
        INSERT INTO market.assets (
            symbol,
            name,
            asset_type,
            sector,
            currency
        )
        VALUES (
            :symbol,
            :name,
            :asset_type,
            :sector,
            :currency
        )
        RETURNING asset_id
        """
    )

    insert_price = text(
        """
        INSERT INTO market.daily_prices (
            asset_id,
            trading_date,
            open,
            high,
            low,
            close,
            adjusted_close,
            volume,
            dividends,
            stock_splits,
            source
        )
        VALUES (
            :asset_id,
            :trading_date,
            :open,
            :high,
            :low,
            :close,
            :adjusted_close,
            :volume,
            :dividends,
            :stock_splits,
            :source
        )
        """
    )

    with database_engine.begin() as connection:
        identity = connection.execute(text("SELECT current_database(), current_user")).one()

        assert tuple(identity) == (
            "quantscope_test",
            "quantscope_test_user",
        )

        for symbol in SYMBOLS:
            asset_id = connection.execute(
                insert_asset,
                {
                    "symbol": symbol,
                    "name": f"Synthetic {symbol}",
                    "asset_type": ("etf" if symbol == "SPY" else "stock"),
                    "sector": "Test",
                    "currency": "USD",
                },
            ).scalar_one()

            records = []

            for trading_date, value in prices[symbol].items():
                price = float(value)

                records.append(
                    {
                        "asset_id": asset_id,
                        "trading_date": trading_date.date(),
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "adjusted_close": price,
                        "volume": 1_000_000,
                        "dividends": 0.0,
                        "stock_splits": 0.0,
                        "source": "synthetic_test",
                    }
                )

            connection.execute(
                insert_price,
                records,
            )

    return prices


class TestDatabaseBacktesting:
    def test_database_price_retrieval(self, market_prices):
        retrieved = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field="adjusted_close",
        )

        assert retrieved.shape == (120, 3)
        assert retrieved.columns.tolist() == SYMBOLS

        np.testing.assert_allclose(
            retrieved.to_numpy(),
            market_prices.to_numpy(),
            rtol=1e-12,
        )

        assert retrieved.index.equals(market_prices.index)

    def test_complete_market_backtest(
        self,
        market_prices,
        config,
    ):
        result = run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
        )

        assert isinstance(result, BacktestResult)
        assert result.assets == tuple(SYMBOLS)
        assert result.historical_observation_count == 120
        assert result.evaluation_return_count == 108

        assert result.final_wealth > 0.0
        assert np.isfinite(result.final_wealth)
        assert result.benchmark is None

    def test_direct_and_database_equivalence(
        self,
        market_prices,
        config,
    ):
        direct = run_backtest(
            market_prices,
            config,
        )

        retrieved = run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
        )

        np.testing.assert_allclose(
            retrieved.execution.wealth.to_numpy(),
            direct.execution.wealth.to_numpy(),
            rtol=1e-12,
        )

        assert retrieved.total_return == pytest.approx(direct.total_return)

        assert retrieved.performance.total_transaction_cost == (
            pytest.approx(direct.performance.total_transaction_cost)
        )

    def test_internal_benchmark(
        self,
        market_prices,
        config,
    ):
        result = run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
            benchmark_symbol="SPY",
        )

        benchmark = result.benchmark

        assert benchmark is not None
        assert benchmark.benchmark_name == "SPY"

        assert benchmark.benchmark_wealth.index.equals(result.execution.wealth.index)

        aligned = market_prices["SPY"].loc[result.evaluation_start : result.evaluation_end]

        expected = config.initial_capital * aligned.iloc[-1] / aligned.iloc[0]

        assert benchmark.benchmark_final_wealth == (pytest.approx(expected))

    def test_external_benchmark(
        self,
        market_prices,
        config,
    ):
        result = run_market_backtest(
            ["AAPL", "MSFT"],
            START,
            END,
            config,
            benchmark_symbol="SPY",
        )

        assert result.assets == ("AAPL", "MSFT")
        assert result.asset_count == 2

        assert result.benchmark is not None
        assert result.benchmark.benchmark_name == "SPY"

        assert "SPY" not in result.plan.target_weights.columns

    def test_custom_weight_portfolio(
        self,
        market_prices,
        config,
    ):
        current = replace(
            config,
            method="custom_weight",
        )

        weights = pd.Series(
            [0.60, 0.40],
            index=["AAPL", "MSFT"],
        )

        result = run_market_backtest(
            ["AAPL", "MSFT"],
            START,
            END,
            current,
            custom_weights=weights,
            benchmark_symbol="SPY",
        )

        np.testing.assert_allclose(
            result.plan.initial_decision.weights.to_numpy(),
            [0.60, 0.40],
        )

        assert result.benchmark is not None

    @pytest.mark.parametrize(
        "window_type",
        ["rolling", "expanding"],
    )
    def test_optimized_portfolio(
        self,
        market_prices,
        config,
        window_type,
    ):
        current = replace(
            config,
            method="minimum_variance",
            window_type=window_type,
            constraints=PortfolioConstraints(max_weight=0.60),
        )

        result = run_market_backtest(
            SYMBOLS,
            START,
            END,
            current,
        )

        targets = result.plan.target_weights

        np.testing.assert_allclose(
            targets.sum(axis=1),
            1.0,
            atol=1e-10,
        )

        assert (targets.to_numpy() >= -1e-10).all()
        assert (targets.to_numpy() <= 0.60 + 1e-10).all()

        assert result.config.window_type == window_type

    def test_transaction_cost_reconciliation(
        self,
        market_prices,
        config,
    ):
        result = run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
        )

        execution = result.execution
        performance = result.performance

        assert performance.total_transaction_cost > 0.0

        assert performance.total_transaction_cost == (
            pytest.approx(execution.transaction_costs.sum())
        )

        assert result.walk_forward.total_transaction_cost == (
            pytest.approx(performance.total_transaction_cost)
        )

    def test_walk_forward_reconciliation(
        self,
        market_prices,
        config,
    ):
        result = run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
        )

        walk = result.walk_forward

        assert walk.fold_count == result.plan.decision_count

        assert walk.evaluation_return_count == (result.evaluation_return_count)

        assert walk.compounded_net_return == pytest.approx(
            result.total_return,
            abs=1e-10,
        )

        assert all(
            fold.training_end <= fold.signal_date < fold.execution_date < fold.evaluation_start
            for fold in walk.folds
        )

    def test_json_serializable_result(
        self,
        market_prices,
        config,
    ):
        result = run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
            benchmark_symbol="SPY",
        )

        serialized = json.dumps(
            result.summary(),
            allow_nan=False,
        )

        parsed = json.loads(serialized)

        assert parsed["assets"] == SYMBOLS
        assert parsed["benchmark_name"] == "SPY"
        assert parsed["evaluation_returns"] == 108

    def test_self_benchmark_numerical_stability(
        self,
        market_prices,
        config,
    ):
        current = replace(
            config,
            rebalance_frequency="never",
            transaction_cost_bps=0.0,
        )

        result = run_market_backtest(
            ["SPY"],
            START,
            END,
            current,
            benchmark_symbol="SPY",
        )

        benchmark = result.benchmark

        assert benchmark is not None

        assert benchmark.relative_total_return == pytest.approx(
            0.0,
            abs=1e-12,
        )

        assert benchmark.annualized_tracking_error <= 1e-12
        assert benchmark.information_ratio is None
        assert benchmark.beta == pytest.approx(1.0)
        assert benchmark.correlation == pytest.approx(1.0)


class TestDatabaseSafety:
    def test_backtesting_does_not_modify_market_data(
        self,
        market_prices,
        config,
        database_engine,
    ):
        query = text(
            """
            SELECT *
            FROM market.daily_prices
            ORDER BY asset_id, trading_date
            """
        )

        with database_engine.connect() as connection:
            before = connection.execute(query).all()

        run_market_backtest(
            SYMBOLS,
            START,
            END,
            config,
            benchmark_symbol="SPY",
        )

        with database_engine.connect() as connection:
            after = connection.execute(query).all()

        assert len(before) == 360
        assert before == after

    def test_missing_asset(
        self,
        market_prices,
        config,
    ):
        with pytest.raises(BacktestDataError):
            run_market_backtest(
                ["MISSING_ASSET"],
                START,
                END,
                config,
            )

    def test_missing_external_benchmark(
        self,
        market_prices,
        config,
    ):
        with pytest.raises(BacktestDataError):
            run_market_backtest(
                ["AAPL", "MSFT"],
                START,
                END,
                config,
                benchmark_symbol="MISSING_ASSET",
            )

    def test_empty_historical_period(
        self,
        market_prices,
        config,
    ):
        with pytest.raises(BacktestDataError):
            run_market_backtest(
                SYMBOLS,
                date(1990, 1, 1),
                date(1991, 1, 1),
                config,
            )
