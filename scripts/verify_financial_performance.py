"""Verify annualized financial performance and risk calculations."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.performance import (
    calculate_annualized_arithmetic_return,
    calculate_annualized_return,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    convert_annual_risk_free_rate,
)
from quantscope.analytics.returns import (
    calculate_simple_returns,
    calculate_total_return,
)
from quantscope.analytics.risk import (
    calculate_annualized_downside_deviation,
    calculate_annualized_volatility,
    calculate_downside_deviation,
    calculate_volatility,
)
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols


def main() -> int:
    """Verify financial performance against historical observations."""
    started = perf_counter()

    periods_per_year = 252
    annual_risk_free_rate = 0.0

    print("=" * 80)
    print("QUANTSCOPE - FINANCIAL PERFORMANCE VERIFICATION")
    print("=" * 80)

    try:
        prices = get_price_matrix(
            symbols=get_symbols(),
            start=date(2020, 1, 1),
            end=date(2025, 1, 1),
        )

        retrieved_at = perf_counter()

        returns = calculate_simple_returns(prices)

        total_return = calculate_total_return(prices)

        annualized_return = calculate_annualized_return(
            returns,
            periods_per_year,
        )

        arithmetic_return = calculate_annualized_arithmetic_return(
            returns,
            periods_per_year,
        )

        daily_volatility = calculate_volatility(returns)

        annualized_volatility = calculate_annualized_volatility(
            returns,
            periods_per_year,
        )

        downside_deviation = calculate_downside_deviation(
            returns,
            annual_risk_free_rate,
            periods_per_year,
        )

        annualized_downside = calculate_annualized_downside_deviation(
            returns,
            annual_risk_free_rate,
            periods_per_year,
        )

        sharpe_ratio = calculate_sharpe_ratio(
            returns,
            annual_risk_free_rate,
            periods_per_year,
        )

        sortino_ratio = calculate_sortino_ratio(
            returns,
            annual_risk_free_rate,
            periods_per_year,
        )

        calculated_at = perf_counter()

        summary = pd.DataFrame(
            {
                "Total Return (%)": total_return * 100,
                "Annual Return (%)": annualized_return * 100,
                "Arithmetic Return (%)": arithmetic_return * 100,
                "Annual Volatility (%)": annualized_volatility * 100,
                "Downside Risk (%)": annualized_downside * 100,
                "Sharpe": sharpe_ratio,
                "Sortino": sortino_ratio,
            }
        )

        summary = summary.sort_values(
            "Sharpe",
            ascending=False,
        )

        print("\nCalculation assumptions:")
        print("-" * 80)
        print(f"Assets:                   {prices.shape[1]}")
        print(f"Price observations:       {len(prices):,}")
        print(f"Return observations:      {len(returns):,}")
        print(f"Trading periods per year: {periods_per_year}")
        print(f"Annual risk-free rate:    {annual_risk_free_rate:.2%}")
        print("Risk-free rate is an analytical assumption.")
        print("Volatility convention:    Sample standard deviation")
        print("Price field:              Adjusted close")

        print("\nHistorical performance and risk:")
        print("-" * 80)
        print(summary.round(4).to_string())

        periodic_rate = convert_annual_risk_free_rate(
            annual_risk_free_rate,
            periods_per_year,
        )

        expected_annualized = (prices.iloc[-1] / prices.iloc[0]) ** (
            periods_per_year / len(returns)
        ) - 1

        np.testing.assert_allclose(
            annualized_return,
            expected_annualized,
            rtol=1e-10,
            atol=1e-12,
        )

        expected_volatility = np.std(
            returns.to_numpy(),
            axis=0,
            ddof=1,
        ) * np.sqrt(periods_per_year)

        np.testing.assert_allclose(
            annualized_volatility,
            expected_volatility,
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            annualized_volatility,
            daily_volatility * np.sqrt(periods_per_year),
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            annualized_downside,
            downside_deviation * np.sqrt(periods_per_year),
            rtol=1e-10,
            atol=1e-12,
        )

        expected_excess_return = (returns.mean() - periodic_rate) * periods_per_year

        np.testing.assert_allclose(
            sharpe_ratio,
            expected_excess_return / annualized_volatility,
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            sortino_ratio,
            expected_excess_return / annualized_downside,
            rtol=1e-10,
            atol=1e-12,
        )

        assert np.isfinite(summary.to_numpy()).all()

        print("\nMathematical consistency checks:")
        print("-" * 80)
        print("[OK] Geometric annualization")
        print("[OK] Sample volatility calculation")
        print("[OK] Annualized volatility consistency")
        print("[OK] Annualized downside deviation")
        print("[OK] Sharpe ratio consistency")
        print("[OK] Sortino ratio consistency")
        print("[OK] Finite financial performance results")

        print("\nHistorical metric leaders:")
        print("-" * 80)
        print(f"Highest annualized return: {summary['Annual Return (%)'].idxmax()}")
        print(f"Lowest annualized volatility: {summary['Annual Volatility (%)'].idxmin()}")
        print(f"Highest Sharpe ratio: {summary['Sharpe'].idxmax()}")
        print(f"Highest Sortino ratio: {summary['Sortino'].idxmax()}")

        print("\nPerformance benchmark:")
        print("-" * 80)
        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")
        print(f"Financial calculations: {calculated_at - retrieved_at:.4f} seconds")
        print(f"Total verification: {perf_counter() - started:.4f} seconds")

        print("\nFinancial performance verification completed.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
