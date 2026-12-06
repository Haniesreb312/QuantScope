"""Verify financial dependence using historical market observations."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.dependence import (
    calculate_annualized_covariance_matrix,
    calculate_correlation_matrix,
    calculate_covariance_matrix,
    calculate_portfolio_variance,
    calculate_portfolio_volatility,
    calculate_rolling_correlation,
)
from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.analytics.risk import calculate_annualized_volatility
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols


def main() -> int:
    """Verify covariance, correlation and portfolio risk."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - FINANCIAL DEPENDENCE VERIFICATION")
    print("=" * 90)

    try:
        symbols = get_symbols()

        prices = get_price_matrix(
            symbols=symbols,
            start=date(2020, 1, 1),
            end=date(2025, 1, 1),
        )

        retrieved_at = perf_counter()

        returns = calculate_simple_returns(prices)

        covariance = calculate_covariance_matrix(returns)

        annualized_covariance = calculate_annualized_covariance_matrix(returns)

        pearson = calculate_correlation_matrix(
            returns,
            method="pearson",
        )

        spearman = calculate_correlation_matrix(
            returns,
            method="spearman",
        )

        rolling_correlation = calculate_rolling_correlation(
            returns["AAPL"],
            returns["SPY"],
            window=30,
        )

        weights = pd.Series(
            1.0 / len(symbols),
            index=symbols,
        )

        portfolio_variance = calculate_portfolio_variance(
            weights,
            annualized_covariance,
        )

        portfolio_volatility = calculate_portfolio_volatility(
            weights,
            annualized_covariance,
        )

        portfolio_returns = returns.dot(weights)

        independent_volatility = calculate_annualized_volatility(portfolio_returns)

        calculated_at = perf_counter()

        print("\nMatrix dimensions:")
        print("-" * 90)
        print(f"Return matrix:                {returns.shape}")
        print(f"Daily covariance matrix:      {covariance.shape}")
        print(f"Annualized covariance matrix: {annualized_covariance.shape}")
        print(f"Pearson correlation matrix:   {pearson.shape}")
        print(f"Spearman correlation matrix:  {spearman.shape}")

        print("\nPearson correlation matrix:")
        print("-" * 90)
        print(pearson.round(3).to_string())

        selected_assets = [
            "AAPL",
            "MSFT",
            "NVDA",
            "SPY",
            "GLD",
            "TLT",
        ]

        print("\nSelected asset Spearman correlations:")
        print("-" * 90)
        print(
            spearman.loc[
                selected_assets,
                selected_assets,
            ]
            .round(4)
            .to_string()
        )

        pairs = []

        for i, first in enumerate(symbols):
            for second in symbols[i + 1 :]:
                pairs.append(
                    {
                        "Asset A": first,
                        "Asset B": second,
                        "Correlation": pearson.loc[first, second],
                    }
                )

        pairwise = pd.DataFrame(pairs)

        pairwise = pairwise.sort_values(
            "Correlation",
            ascending=False,
        )

        print("\nHighest Pearson correlations:")
        print("-" * 90)
        print(pairwise.head(5).round(4).to_string(index=False))

        print("\nLowest Pearson correlations:")
        print("-" * 90)
        print(pairwise.tail(5).round(4).to_string(index=False))

        print("\nRolling correlation - AAPL and SPY:")
        print("-" * 90)
        print("Window: 30 trading observations")
        print(f"Valid observations: {rolling_correlation.notna().sum():,}")
        print(f"Minimum: {rolling_correlation.min():.6f}")
        print(f"Maximum: {rolling_correlation.max():.6f}")
        print(f"Mean:    {rolling_correlation.mean():.6f}")
        print(f"Latest:  {rolling_correlation.iloc[-1]:.6f}")

        print("\nEqual-weight portfolio risk:")
        print("-" * 90)
        print(f"Assets:                      {len(weights)}")
        print(f"Allocation per asset:        {weights.iloc[0]:.4%}")
        print(f"Total allocation:            {weights.sum():.4%}")
        print(f"Annualized variance:         {portfolio_variance:.8f}")
        print(f"Annualized volatility:       {portfolio_volatility:.4%}")
        print(f"Independent volatility:      {independent_volatility:.4%}")

        asset_volatility = calculate_annualized_volatility(returns)

        weighted_asset_volatility = float(asset_volatility.dot(weights))

        print(f"Weighted individual risk:    {weighted_asset_volatility:.4%}")

        print(
            f"Diversification reduction:   {weighted_asset_volatility - portfolio_volatility:.4%}"
        )

        np.testing.assert_allclose(
            covariance.to_numpy(),
            np.cov(
                returns.to_numpy(),
                rowvar=False,
                ddof=1,
            ),
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            pearson.to_numpy(),
            np.corrcoef(
                returns.to_numpy(),
                rowvar=False,
            ),
            rtol=1e-10,
            atol=1e-12,
        )

        for matrix in [
            covariance,
            annualized_covariance,
            pearson,
            spearman,
        ]:
            np.testing.assert_allclose(
                matrix,
                matrix.T,
                atol=1e-12,
            )

        for matrix in [pearson, spearman]:
            np.testing.assert_allclose(
                np.diag(matrix),
                np.ones(len(symbols)),
                atol=1e-12,
            )

            assert (np.abs(matrix.to_numpy()) <= 1 + 1e-12).all()

        eigenvalues = np.linalg.eigvalsh(annualized_covariance.to_numpy())

        assert eigenvalues.min() >= -1e-12

        np.testing.assert_allclose(
            np.diag(annualized_covariance),
            asset_volatility.to_numpy() ** 2,
            rtol=1e-10,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            portfolio_volatility,
            independent_volatility,
            rtol=1e-10,
            atol=1e-12,
        )

        assert len(pairwise) == len(symbols) * (len(symbols) - 1) // 2

        assert portfolio_volatility <= weighted_asset_volatility + 1e-12

        print("\nMathematical consistency checks:")
        print("-" * 90)
        print("[OK] Independent NumPy covariance calculation")
        print("[OK] Independent NumPy correlation calculation")
        print("[OK] Matrix symmetry")
        print("[OK] Correlation diagonal and bounds")
        print("[OK] Positive semidefinite covariance")
        print("[OK] Covariance diagonal and asset volatility")
        print("[OK] Portfolio volatility consistency")
        print("[OK] Unique asset pair count")
        print("[OK] Diversification inequality")

        print("\nAdditional diagnostics:")
        print("-" * 90)
        print(f"Unique asset pairs: {len(pairwise)}")
        print(f"Minimum covariance eigenvalue: {eigenvalues.min():.10f}")

        print("\nPerformance benchmark:")
        print("-" * 90)
        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")
        print(f"Financial calculations: {calculated_at - retrieved_at:.4f} seconds")
        print(f"Total verification: {perf_counter() - started:.4f} seconds")

        print("\nFinancial dependence verification completed.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
