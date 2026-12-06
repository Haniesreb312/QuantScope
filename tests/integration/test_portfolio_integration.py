"""PostgreSQL integration tests for portfolio intelligence."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantscope.database.repositories import (
    get_asset_count,
    get_daily_price_count,
    upsert_assets,
    upsert_daily_prices,
)
from quantscope.database.session import session_scope
from quantscope.portfolio.constraints import PortfolioConstraints
from quantscope.portfolio.exceptions import (
    PortfolioConstraintError,
    PortfolioValidationError,
)
from quantscope.portfolio.service import (
    PortfolioConfig,
    analyze_market_portfolio,
)

START = date(2024, 1, 2)
END = date(2024, 1, 12)

SYMBOLS = ["AAPL", "MSFT", "SPY"]

DATES = [
    date(2024, 1, 2),
    date(2024, 1, 3),
    date(2024, 1, 4),
    date(2024, 1, 5),
    date(2024, 1, 8),
    date(2024, 1, 9),
    date(2024, 1, 10),
    date(2024, 1, 11),
]


@pytest.fixture
def populated_market(database_engine):
    """Populate only the isolated integration database."""
    prices = {
        "AAPL": [100, 103, 101, 105, 104, 108, 107, 110],
        "MSFT": [200, 198, 205, 203, 210, 208, 215, 220],
        "SPY": [400, 405, 403, 408, 406, 410, 414, 416],
    }

    with session_scope() as session:
        asset_ids = upsert_assets(session)

        records = []

        for symbol, values in prices.items():
            for trading_date, value in zip(
                DATES,
                values,
                strict=True,
            ):
                price = float(value)

                records.append(
                    {
                        "asset_id": asset_ids[symbol],
                        "trading_date": trading_date,
                        "open": price,
                        "high": price + 2.0,
                        "low": price - 2.0,
                        "close": price,
                        "adjusted_close": price * 0.95,
                        "volume": 1000000,
                        "dividends": 0.0,
                        "stock_splits": 0.0,
                        "source": "synthetic",
                    }
                )

        upsert_daily_prices(session, records)

    return prices


def run_portfolio(config=None, custom_weights=None):
    """Analyze the synthetic PostgreSQL market dataset."""
    if config is None:
        config = PortfolioConfig(
            periods_per_year=12,
            frontier_points=5,
        )

    return analyze_market_portfolio(
        SYMBOLS,
        START,
        END,
        config=config,
        custom_weights=custom_weights,
    )


class TestPortfolioDatabaseIntegration:
    def test_equal_weight_portfolio(self, populated_market):
        result = run_portfolio()

        assert result.asset_count == 3
        assert result.price_observations == 8
        assert result.return_observations == 7

        np.testing.assert_allclose(
            result.weights,
            np.full(3, 1.0 / 3.0),
        )

    def test_frontier_generation(self, populated_market):
        result = run_portfolio()

        assert result.frontier.point_count == 5
        assert result.frontier.weights.shape == (5, 3)

    def test_adjusted_price_retrieval(self, populated_market):
        result = run_portfolio()

        assert result.prices.loc[
            result.prices.index[0],
            "AAPL",
        ] == pytest.approx(95.0)

    def test_unadjusted_price_retrieval(self, populated_market):
        result = run_portfolio(
            PortfolioConfig(
                price_field="close",
                include_frontier=False,
            )
        )

        assert result.prices.iloc[0]["AAPL"] == pytest.approx(100.0)

    def test_custom_allocations(self, populated_market):
        result = run_portfolio(
            PortfolioConfig(
                method="custom_weight",
                include_frontier=False,
            ),
            custom_weights={
                "AAPL": 0.5,
                "MSFT": 0.3,
                "SPY": 0.2,
            },
        )

        np.testing.assert_allclose(
            result.weights,
            [0.5, 0.3, 0.2],
        )

    @pytest.mark.parametrize(
        "method",
        ["minimum_variance", "maximum_sharpe"],
    )
    def test_optimized_portfolios(self, populated_market, method):
        result = run_portfolio(
            PortfolioConfig(
                method=method,
                periods_per_year=12,
                constraints=PortfolioConstraints(max_weight=0.6),
                include_frontier=False,
            )
        )

        assert result.optimization is not None
        assert result.weights.sum() == pytest.approx(1.0)
        assert result.weights.max() <= 0.6 + 1e-10

        assert result.expected_portfolio_volatility == pytest.approx(result.optimization.volatility)

    def test_target_return_portfolio(self, populated_market):
        baseline = run_portfolio()

        target = (baseline.minimum_feasible_return + baseline.maximum_feasible_return) / 2.0

        result = run_portfolio(
            PortfolioConfig(
                method="target_return",
                periods_per_year=12,
                target_return=target,
                include_frontier=False,
            )
        )

        assert result.expected_portfolio_return == pytest.approx(
            target,
            abs=1e-8,
        )

    def test_buy_and_hold_final_wealth(self, populated_market):
        result = run_portfolio(
            PortfolioConfig(
                strategy="buy_and_hold",
                initial_capital=30000.0,
                include_frontier=False,
            )
        )

        expected = 10000.0 * (110.0 / 100.0 + 220.0 / 200.0 + 416.0 / 400.0)

        assert result.performance.final_wealth == pytest.approx(expected)

    def test_risk_contribution_reconciliation(self, populated_market):
        result = run_portfolio()

        contributions = result.risk_contributions.contributions

        assert contributions["percentage_risk_contribution"].sum() == pytest.approx(1.0)

        assert contributions["component_risk_contribution"].sum() == pytest.approx(
            result.expected_portfolio_volatility
        )

    def test_constant_weight_volatility(self, populated_market):
        result = run_portfolio()

        assert result.performance.annualized_volatility == pytest.approx(
            result.expected_portfolio_volatility
        )

    def test_custom_financial_parameters(self, populated_market):
        result = run_portfolio(
            PortfolioConfig(
                initial_capital=25000.0,
                annual_risk_free_rate=0.03,
                periods_per_year=12,
                confidence_level=0.99,
                include_frontier=False,
            )
        )

        assert result.capital_allocations.sum() == pytest.approx(25000.0)

        assert result.performance.confidence_level == 0.99
        assert result.performance.annual_risk_free_rate == 0.03

    def test_missing_market_observations(self, populated_market):
        with pytest.raises(PortfolioValidationError):
            analyze_market_portfolio(
                ["AAPL"],
                date(2025, 1, 1),
                date(2025, 2, 1),
            )

    def test_infeasible_allocation(self, populated_market):
        with pytest.raises(PortfolioConstraintError):
            run_portfolio(
                PortfolioConfig(
                    constraints=PortfolioConstraints(max_weight=0.2),
                    include_frontier=False,
                )
            )

    def test_repeated_analysis_consistency(self, populated_market):
        first = run_portfolio()
        second = run_portfolio()

        pd.testing.assert_frame_equal(
            first.asset_summary,
            second.asset_summary,
        )

        pd.testing.assert_frame_equal(
            first.frontier.points,
            second.frontier.points,
        )

    def test_database_record_counts_unchanged(self, populated_market):
        with session_scope() as session:
            before = (
                get_asset_count(session),
                get_daily_price_count(session),
            )

        run_portfolio()

        with session_scope() as session:
            after = (
                get_asset_count(session),
                get_daily_price_count(session),
            )

        assert before == after
        assert after[1] == 24

    def test_asset_order_preserved(self, populated_market):
        result = analyze_market_portfolio(
            ["SPY", "AAPL", "MSFT"],
            START,
            END,
            config=PortfolioConfig(include_frontier=False),
        )

        assert result.weights.index.tolist() == [
            "SPY",
            "AAPL",
            "MSFT",
        ]

    def test_exponential_return_model(self, populated_market):
        historical = run_portfolio(
            PortfolioConfig(
                expected_return_method="historical_mean",
                include_frontier=False,
            )
        )

        exponential = run_portfolio(
            PortfolioConfig(
                expected_return_method="exponential",
                exponential_span=3,
                include_frontier=False,
            )
        )

        assert not np.allclose(
            historical.expected_returns,
            exponential.expected_returns,
        )
