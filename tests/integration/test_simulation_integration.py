"""PostgreSQL integration tests for Monte Carlo portfolio simulations."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from quantscope.analytics.market_data import get_price_matrix
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.service import PortfolioConfig
from quantscope.simulation.config import SimulationConfig
from quantscope.simulation.exceptions import SimulationError
from quantscope.simulation.scenarios import (
    SimulationScenario,
    get_predefined_scenario,
)
from quantscope.simulation.service import (
    simulate_market_portfolio,
    simulate_portfolio,
)

SYMBOLS = ["SIM_A", "SIM_B", "SIM_C"]

START = date(2024, 1, 1)
END = date(2024, 2, 1)

METHODS = [
    "gbm",
    "historical_bootstrap",
]

STRATEGIES = [
    "constant_weight",
    "buy_and_hold",
]


@pytest.fixture
def config():
    return SimulationConfig(
        num_simulations=100,
        horizon=20,
        initial_capital=10_000.0,
        target_return=0.10,
        confidence_level=0.95,
        batch_size=25,
        seed=42,
    )


@pytest.fixture
def market_prices(database_engine):
    """Populate the isolated test database with synthetic prices."""

    dates = pd.bdate_range(
        "2024-01-02",
        periods=15,
    )

    prices = pd.DataFrame(
        {
            "SIM_A": [
                100,
                103,
                101,
                105,
                107,
                104,
                109,
                112,
                110,
                115,
                113,
                118,
                116,
                121,
                124,
            ],
            "SIM_B": [
                200,
                202,
                205,
                201,
                208,
                211,
                207,
                215,
                213,
                219,
                216,
                223,
                225,
                222,
                230,
            ],
            "SIM_C": [
                400,
                404,
                401,
                406,
                409,
                412,
                410,
                414,
                418,
                416,
                420,
                424,
                421,
                426,
                430,
            ],
        },
        index=dates,
        dtype=np.float64,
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

        assert identity[0] == "quantscope_test"
        assert identity[1] == "quantscope_test_user"

        for symbol in SYMBOLS:
            asset_id = connection.execute(
                insert_asset,
                {
                    "symbol": symbol,
                    "name": f"Synthetic asset {symbol}",
                    "asset_type": "stock",
                    "sector": "Technology",
                    "currency": "USD",
                },
            ).scalar_one()

            records = []

            for trading_date, value in prices[symbol].items():
                close = float(value)

                records.append(
                    {
                        "asset_id": asset_id,
                        "trading_date": trading_date.date(),
                        "open": close * 0.995,
                        "high": close * 1.01,
                        "low": close * 0.99,
                        "close": close,
                        "adjusted_close": close * 0.98,
                        "volume": 100_000,
                        "dividends": 0.0,
                        "stock_splits": 0.0,
                        "source": "integration_test",
                    }
                )

            connection.execute(
                insert_price,
                records,
            )

    return prices


def snapshot_market(database_engine):
    """Read all stored market records for mutation checks."""
    with database_engine.connect() as connection:
        assets = connection.execute(
            text(
                """
                SELECT *
                FROM market.assets
                ORDER BY asset_id
                """
            )
        ).all()

        prices = connection.execute(
            text(
                """
                SELECT *
                FROM market.daily_prices
                ORDER BY asset_id, trading_date
                """
            )
        ).all()

    return assets, prices


class TestMarketSimulationIntegration:
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_complete_market_pipeline(
        self,
        market_prices,
        config,
        method,
        strategy,
    ):
        current = replace(
            config,
            method=method,
            strategy=strategy,
        )

        result = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        assert result.assets == tuple(SYMBOLS)
        assert result.asset_count == 3
        assert result.simulation_count == 100
        assert result.horizon == 20
        assert result.batch_count == 4

        assert result.historical_price_observations == 15
        assert result.historical_return_observations == 14

        assert result.wealth_paths.shape == (100, 21)
        assert np.isfinite(result.wealth_paths).all()
        assert (result.wealth_paths > 0.0).all()

        np.testing.assert_array_equal(
            result.wealth_paths[:, 0],
            np.full(100, 10_000.0),
        )

        assert result.weights.sum() == pytest.approx(1.0)

        assert result.risk.expected_shortfall >= (result.risk.value_at_risk - 1e-12)

        assert not result.wealth_paths.flags.writeable

    @pytest.mark.parametrize("method", METHODS)
    def test_database_and_direct_equivalence(
        self,
        market_prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
        )

        direct = simulate_portfolio(
            market_prices * 0.98,
            config=current,
        )

        database = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        np.testing.assert_allclose(
            database.wealth_paths,
            direct.wealth_paths,
            rtol=1e-12,
            atol=1e-8,
        )

    def test_historical_date_filtering(
        self,
        market_prices,
        config,
    ):
        start = date(2024, 1, 5)
        end = date(2024, 1, 16)

        result = simulate_market_portfolio(
            SYMBOLS,
            start,
            end,
            config=config,
        )

        expected = market_prices.loc[
            (market_prices.index >= pd.Timestamp(start)) & (market_prices.index < pd.Timestamp(end))
        ]

        assert result.historical_price_observations == len(expected)

        assert result.historical_return_observations == (len(expected) - 1)

        assert pd.Timestamp(result.historical_start) == expected.index[0]

        assert pd.Timestamp(result.historical_end) == expected.index[-1]

    def test_close_price_field(
        self,
        market_prices,
        config,
    ):
        current = replace(
            config,
            price_field="close",
        )

        retrieved = get_price_matrix(
            SYMBOLS,
            START,
            END,
            price_field="close",
        )

        np.testing.assert_allclose(
            retrieved,
            market_prices,
            atol=1e-12,
        )

        result = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        direct = simulate_portfolio(
            market_prices,
            config=current,
        )

        np.testing.assert_allclose(
            result.wealth_paths,
            direct.wealth_paths,
            rtol=1e-12,
            atol=1e-8,
        )

    def test_requested_asset_order(
        self,
        market_prices,
        config,
    ):
        symbols = ["SIM_C", "SIM_A", "SIM_B"]

        result = simulate_market_portfolio(
            symbols,
            START,
            END,
            config=config,
        )

        assert result.assets == tuple(symbols)
        assert result.weights.index.tolist() == symbols

    def test_single_asset(
        self,
        market_prices,
        config,
    ):
        result = simulate_market_portfolio(
            ["SIM_A"],
            START,
            END,
            config=config,
        )

        assert result.asset_count == 1
        assert result.weights.iloc[0] == 1.0

    def test_custom_allocations(
        self,
        market_prices,
        config,
    ):
        weights = pd.Series(
            [0.2, 0.5, 0.3],
            index=["SIM_C", "SIM_A", "SIM_B"],
        )

        result = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=config,
            weights=weights,
        )

        np.testing.assert_allclose(
            result.weights,
            [0.5, 0.3, 0.2],
        )

        np.testing.assert_allclose(
            result.capital_allocations,
            [5000.0, 3000.0, 2000.0],
        )


class TestMarketOptimizationIntegration:
    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimized_portfolio(
        self,
        market_prices,
        config,
        method,
    ):
        portfolio = PortfolioConfig(
            method=method,
            constraints=PortfolioConstraints(
                max_weight=0.6,
            ),
            include_frontier=False,
        )

        result = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=config,
            portfolio_config=portfolio,
        )

        assert result.portfolio_analysis is not None

        assert result.weights.sum() == pytest.approx(1.0)

        assert result.weights.max() <= 0.6 + 1e-10
        assert (result.weights >= 0.0).all()

        np.testing.assert_allclose(
            result.weights,
            result.portfolio_analysis.weights,
            atol=1e-10,
        )

    def test_target_return_optimization(
        self,
        market_prices,
        config,
    ):
        target = float(market_prices.pct_change().iloc[1:].mean().mean() * config.periods_per_year)

        portfolio = PortfolioConfig(
            method="target_return",
            target_return=target,
            include_frontier=False,
        )

        result = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=config,
            portfolio_config=portfolio,
        )

        assert result.portfolio_analysis.expected_portfolio_return == pytest.approx(
            target, abs=1e-8
        )

    def test_infeasible_optimization(
        self,
        market_prices,
        config,
    ):
        portfolio = PortfolioConfig(
            method="minimum_variance",
            constraints=PortfolioConstraints(
                max_weight=0.2,
            ),
            include_frontier=False,
        )

        with pytest.raises(SimulationError):
            simulate_market_portfolio(
                SYMBOLS,
                START,
                END,
                config=config,
                portfolio_config=portfolio,
            )


class TestMarketScenarioIntegration:
    @pytest.mark.parametrize("method", METHODS)
    def test_severe_stress(
        self,
        market_prices,
        config,
        method,
    ):
        scenario = get_predefined_scenario("severe_stress")

        result = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=replace(
                config,
                method=method,
            ),
            scenario=scenario,
        )

        assert result.scenario.name == "severe_stress"
        assert np.isfinite(result.wealth_paths).all()

    @pytest.mark.parametrize("method", METHODS)
    def test_drift_sensitivity(
        self,
        market_prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
        )

        baseline = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        stressed = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
            scenario=SimulationScenario(
                name="drift_stress",
                annual_log_drift_adjustment=-0.20,
            ),
        )

        expected = baseline.wealth_paths * np.exp(
            -0.20 * np.arange(current.horizon + 1) / current.periods_per_year
        )

        np.testing.assert_allclose(
            stressed.wealth_paths,
            expected,
            rtol=1e-10,
            atol=1e-8,
        )


class TestMarketReproducibility:
    @pytest.mark.parametrize("method", METHODS)
    def test_seed_reproducibility(
        self,
        market_prices,
        config,
        method,
    ):
        current = replace(
            config,
            method=method,
        )

        first = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        second = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        np.testing.assert_array_equal(
            first.wealth_paths,
            second.wealth_paths,
        )

    def test_unseeded_replay(
        self,
        market_prices,
        config,
    ):
        current = replace(
            config,
            seed=None,
        )

        original = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=current,
        )

        replay = simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=replace(
                current,
                seed=original.effective_seed,
            ),
        )

        np.testing.assert_array_equal(
            original.wealth_paths,
            replay.wealth_paths,
        )


class TestMarketValidationAndIntegrity:
    def test_unknown_asset(
        self,
        market_prices,
        config,
    ):
        with pytest.raises(SimulationError):
            simulate_market_portfolio(
                ["UNKNOWN_SIM_ASSET"],
                START,
                END,
                config=config,
            )

    def test_empty_historical_period(
        self,
        market_prices,
        config,
    ):
        with pytest.raises(SimulationError):
            simulate_market_portfolio(
                SYMBOLS,
                date(1990, 1, 1),
                date(1990, 2, 1),
                config=config,
            )

    def test_insufficient_historical_observations(
        self,
        market_prices,
        config,
    ):
        with pytest.raises(SimulationError):
            simulate_market_portfolio(
                SYMBOLS,
                date(2024, 1, 2),
                date(2024, 1, 4),
                config=config,
            )

    def test_missing_custom_weight(
        self,
        market_prices,
        config,
    ):
        weights = pd.Series(
            [0.5, 0.5],
            index=["SIM_A", "SIM_B"],
        )

        with pytest.raises(SimulationError):
            simulate_market_portfolio(
                SYMBOLS,
                START,
                END,
                config=config,
                weights=weights,
            )

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_database_records_unchanged(
        self,
        database_engine,
        market_prices,
        config,
        method,
        strategy,
    ):
        before = snapshot_market(database_engine)

        assert len(before[0]) == 3
        assert len(before[1]) == 45

        simulate_market_portfolio(
            SYMBOLS,
            START,
            END,
            config=replace(
                config,
                method=method,
                strategy=strategy,
            ),
        )

        after = snapshot_market(database_engine)

        assert before == after
