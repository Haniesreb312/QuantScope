"""Run comprehensive historical quantitative financial analysis."""

import argparse
from datetime import date
from time import perf_counter

import numpy as np

from quantscope.analytics.service import (
    AnalyticsConfig,
    analyze_market,
)
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols


def parse_arguments() -> argparse.Namespace:
    """Parse command-line analytics parameters."""
    parser = argparse.ArgumentParser(description="Run QuantScope historical financial analytics.")

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=get_symbols(),
    )

    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=date(2020, 1, 1),
    )

    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date(2025, 1, 1),
    )

    parser.add_argument(
        "--periods-per-year",
        type=int,
        default=252,
    )

    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.0,
        help="Effective annual rate expressed as a decimal.",
    )

    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--initial-investment",
        type=float,
        default=10000.0,
    )

    parser.add_argument(
        "--price-field",
        choices=["close", "adjusted_close"],
        default="adjusted_close",
    )

    return parser.parse_args()


def main() -> int:
    """Execute the complete financial analytics pipeline."""
    args = parse_arguments()
    started = perf_counter()

    config = AnalyticsConfig(
        periods_per_year=args.periods_per_year,
        annual_risk_free_rate=args.risk_free_rate,
        confidence_level=args.confidence_level,
        initial_investment=args.initial_investment,
        price_field=args.price_field,
    )

    print("=" * 90)
    print("QUANTSCOPE - QUANTITATIVE FINANCIAL ANALYTICS")
    print("=" * 90)

    try:
        result = analyze_market(
            symbols=args.symbols,
            start=args.start,
            end=args.end,
            config=config,
        )

        calculated_at = perf_counter()

        print("\nAnalysis configuration:")
        print("-" * 90)
        print(f"Requested start:       {args.start}")
        print(f"Requested end:         {args.end} (exclusive)")
        print(f"First observation:     {result.prices.index[0].date()}")
        print(f"Last observation:      {result.prices.index[-1].date()}")
        print(f"Assets:                {result.asset_count}")
        print(f"Price observations:   {result.price_observations:,}")
        print(f"Return observations:  {result.return_observations:,}")
        print(f"Price field:           {config.price_field}")
        print(f"Periods per year:      {config.periods_per_year}")
        print(f"Annual risk-free rate: {config.annual_risk_free_rate:.2%}")
        print(f"Confidence level:      {config.confidence_level:.2%}")
        print(f"Initial investment:    ${config.initial_investment:,.2f}")

        summary = result.summary.copy()

        percentage_columns = [
            "total_return",
            "annualized_return",
            "annualized_arithmetic_return",
            "daily_volatility",
            "annualized_volatility",
            "annualized_downside_deviation",
            "max_drawdown",
            "current_drawdown",
            "historical_var",
            "historical_expected_shortfall",
            "parametric_var",
            "parametric_expected_shortfall",
        ]

        summary[percentage_columns] *= 100

        summary = summary.sort_values(
            "sharpe_ratio",
            ascending=False,
        )

        performance = summary[
            [
                "total_return",
                "annualized_return",
                "annualized_volatility",
                "sharpe_ratio",
                "sortino_ratio",
                "final_wealth",
            ]
        ].rename(
            columns={
                "total_return": "Total Return %",
                "annualized_return": "Annual Return %",
                "annualized_volatility": "Annual Vol %",
                "sharpe_ratio": "Sharpe",
                "sortino_ratio": "Sortino",
                "final_wealth": "Final Wealth $",
            }
        )

        risk = summary[
            [
                "max_drawdown",
                "current_drawdown",
                "max_drawdown_duration",
                "historical_var",
                "historical_expected_shortfall",
                "parametric_var",
                "parametric_expected_shortfall",
            ]
        ].rename(
            columns={
                "max_drawdown": "Max DD %",
                "current_drawdown": "Current DD %",
                "max_drawdown_duration": "DD Duration",
                "historical_var": "Hist VaR %",
                "historical_expected_shortfall": "Hist ES %",
                "parametric_var": "Normal VaR %",
                "parametric_expected_shortfall": "Normal ES %",
            }
        )

        print("\nFinancial performance:")
        print("-" * 90)
        print(performance.round(4).to_string())

        print("\nFinancial risk:")
        print("-" * 90)
        print(risk.round(4).to_string())

        print("\nPearson asset correlations:")
        print("-" * 90)
        print(result.pearson_correlation.round(3).to_string())

        print("\nGenerated analytical datasets:")
        print("-" * 90)

        datasets = {
            "Prices": result.prices,
            "Simple returns": result.simple_returns,
            "Log returns": result.log_returns,
            "Cumulative returns": result.cumulative_returns,
            "Wealth index": result.wealth_index,
            "Drawdowns": result.drawdowns,
            "Covariance": result.covariance,
            "Annualized covariance": result.annualized_covariance,
            "Pearson correlation": result.pearson_correlation,
            "Spearman correlation": result.spearman_correlation,
            "Financial summary": result.summary,
        }

        for name, dataset in datasets.items():
            print(f"{name:<25} {str(dataset.shape):>15}")

            assert np.isfinite(dataset.to_numpy()).all()

        np.testing.assert_allclose(
            result.summary["total_return"],
            result.cumulative_returns.iloc[-1],
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            result.summary["final_wealth"],
            result.wealth_index.iloc[-1],
            rtol=1e-10,
            atol=1e-8,
        )

        np.testing.assert_allclose(
            np.diag(result.annualized_covariance),
            result.summary["annualized_volatility"] ** 2,
            rtol=1e-10,
            atol=1e-12,
        )

        print("\nVerification:")
        print("-" * 90)
        print("[OK] All analytical datasets contain finite values")
        print("[OK] Compounded return consistency")
        print("[OK] Wealth index consistency")
        print("[OK] Covariance and volatility consistency")

        print("\nPerformance benchmark:")
        print("-" * 90)
        print(f"Financial metrics per asset: {result.summary.shape[1]}")
        print(f"Total summary metrics:       {result.summary.size}")
        print(f"Retrieval and calculations: {calculated_at - started:.4f} seconds")
        print(f"Complete execution: {perf_counter() - started:.4f} seconds")

        print("\nHistorical analysis only.")
        print("Risk-free rate is a configurable assumption.")
        print("Transaction costs and taxes are excluded.")
        print("Analysis completed successfully.")

        return 0

    except Exception as exc:
        print(f"\nAnalysis failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
