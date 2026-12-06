"""Verify drawdown and tail risk using historical financial observations."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.drawdown import (
    calculate_current_drawdown,
    calculate_drawdown,
    calculate_max_drawdown,
    calculate_max_drawdown_duration,
)
from quantscope.analytics.market_data import get_price_matrix
from quantscope.analytics.returns import calculate_simple_returns
from quantscope.analytics.tail_risk import (
    calculate_expected_shortfall,
    calculate_historical_var,
    calculate_parametric_expected_shortfall,
    calculate_parametric_var,
)
from quantscope.database.connection import dispose_engine
from quantscope.ingestion.universe import get_symbols


def main() -> int:
    """Execute historical drawdown and tail risk verification."""
    started = perf_counter()

    print("=" * 90)
    print("QUANTSCOPE - FINANCIAL RISK VERIFICATION")
    print("=" * 90)

    try:
        prices = get_price_matrix(
            symbols=get_symbols(),
            start=date(2020, 1, 1),
            end=date(2025, 1, 1),
        )

        retrieved_at = perf_counter()

        returns = calculate_simple_returns(prices)

        drawdowns = calculate_drawdown(prices)
        maximum_drawdown = calculate_max_drawdown(prices)
        current_drawdown = calculate_current_drawdown(prices)
        maximum_duration = calculate_max_drawdown_duration(prices)

        historical_var_95 = calculate_historical_var(returns, 0.95)

        historical_var_99 = calculate_historical_var(returns, 0.99)

        historical_es_95 = calculate_expected_shortfall(returns, 0.95)

        historical_es_99 = calculate_expected_shortfall(returns, 0.99)

        parametric_var_95 = calculate_parametric_var(returns, 0.95)

        parametric_es_95 = calculate_parametric_expected_shortfall(returns, 0.95)

        calculated_at = perf_counter()

        drawdown_summary = pd.DataFrame(
            {
                "Max Drawdown (%)": maximum_drawdown * 100,
                "Current Drawdown (%)": current_drawdown * 100,
                "Max Duration": maximum_duration,
            }
        ).sort_values("Max Drawdown (%)")

        risk_summary = pd.DataFrame(
            {
                "Hist VaR 95 (%)": historical_var_95 * 100,
                "Hist ES 95 (%)": historical_es_95 * 100,
                "Hist VaR 99 (%)": historical_var_99 * 100,
                "Hist ES 99 (%)": historical_es_99 * 100,
                "Normal VaR 95 (%)": parametric_var_95 * 100,
                "Normal ES 95 (%)": parametric_es_95 * 100,
            }
        ).sort_values(
            "Hist ES 95 (%)",
            ascending=False,
        )

        print("\nHistorical drawdown analysis:")
        print("-" * 90)
        print(drawdown_summary.round(4).to_string())

        print("\nDaily tail risk analysis:")
        print("-" * 90)
        print(risk_summary.round(4).to_string())

        print("\nTail observation equivalents:")
        print("-" * 90)
        print(f"Return observations: {len(returns):,}")
        print(f"95% confidence: {len(returns) * 0.05:.2f}")
        print(f"99% confidence: {len(returns) * 0.01:.2f}")

        values = prices.to_numpy(dtype=np.float64)

        independent_peaks = np.maximum.accumulate(
            values,
            axis=0,
        )

        independent_drawdowns = values / independent_peaks - 1.0

        np.testing.assert_allclose(
            drawdowns.to_numpy(),
            independent_drawdowns,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            maximum_drawdown.to_numpy(),
            independent_drawdowns.min(axis=0),
            atol=1e-12,
        )

        assert (drawdowns.to_numpy() <= 0).all()
        assert (drawdowns.to_numpy() > -1).all()

        assert (historical_es_95 >= historical_var_95 - 1e-12).all()

        assert (historical_es_99 >= historical_var_99 - 1e-12).all()

        assert (historical_var_99 >= historical_var_95 - 1e-12).all()

        assert (historical_es_99 >= historical_es_95 - 1e-12).all()

        assert (parametric_es_95 >= parametric_var_95 - 1e-12).all()

        assert np.isfinite(drawdown_summary.to_numpy()).all()

        assert np.isfinite(risk_summary.to_numpy()).all()

        print("\nMathematical consistency checks:")
        print("-" * 90)
        print("[OK] Independent NumPy drawdown comparison")
        print("[OK] Maximum drawdown consistency")
        print("[OK] Drawdown bounds")
        print("[OK] Historical ES and VaR relationship")
        print("[OK] Confidence-level monotonicity")
        print("[OK] Parametric ES and VaR relationship")
        print("[OK] Finite financial risk results")

        print("\nHistorical risk extremes:")
        print("-" * 90)
        print(f"Largest maximum drawdown: {maximum_drawdown.idxmin()}")
        print(f"Longest drawdown duration: {maximum_duration.idxmax()}")
        print(f"Highest historical 95% VaR: {historical_var_95.idxmax()}")
        print(f"Highest historical 95% Expected Shortfall: {historical_es_95.idxmax()}")

        print("\nPerformance benchmark:")
        print("-" * 90)
        print(f"Database retrieval: {retrieved_at - started:.4f} seconds")
        print(f"Financial calculations: {calculated_at - retrieved_at:.4f} seconds")
        print(f"Total verification: {perf_counter() - started:.4f} seconds")

        print("\nFinancial risk verification completed successfully.")

        return 0

    except Exception as exc:
        print(f"\nVerification failed: {type(exc).__name__}")
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
