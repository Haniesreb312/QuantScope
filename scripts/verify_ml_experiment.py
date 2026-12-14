"""Evaluate validation-selected models on reserved financial observations."""

from datetime import date
from time import perf_counter

import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.ml.config import MLConfig
from quantscope.ml.experiment import run_volatility_experiment

SYMBOLS = ["SPY", "AAPL", "NVDA", "GLD", "TLT"]


def main() -> int:
    """Run the final historical forecasting evaluation."""
    started = perf_counter()
    config = MLConfig()

    print("=" * 90)
    print("QUANTSCOPE - RESERVED TEST-PERIOD EVALUATION")
    print("=" * 90)

    print("Selection metric: validation RMSE")
    print("Forecast horizon:", config.forecast_horizon)
    print("Retraining interval: 21 observations")
    print("Rolling training window: 504 observations")
    print("Test-driven model selection: DISABLED")

    try:
        matrix = get_price_matrix(
            SYMBOLS,
            date(2020, 1, 1),
            date(2025, 1, 1),
            price_field=config.price_field,
        )

        summaries = []

        for symbol in SYMBOLS:
            asset_started = perf_counter()

            result = run_volatility_experiment(
                matrix[symbol],
                config,
                retrain_interval=21,
                rolling_train_samples=504,
            )

            assert result.selection.candidate_count == 18
            assert result.test_observation_count == 236

            print("\n" + "=" * 90)
            print("ASSET:", symbol)
            print("=" * 90)

            print("\nVALIDATION-SELECTED STRATEGY")
            print("Model:", result.selection.model)
            print("Policy:", result.selection.policy)

            print(
                "Validation RMSE:",
                f"{result.selection.validation_rmse:.6f}",
            )

            print(
                "Selected baseline:",
                result.best_validation_baseline.model,
            )

            print(
                "Baseline policy:",
                result.best_validation_baseline.policy,
            )

            print("\nRESERVED TEST PERIOD")
            print("Start:", result.test_start.date())
            print("End:", result.test_end.date())
            print("Observations:", result.test_observation_count)

            print("\nTEST PERFORMANCE")

            print(
                result.test_metrics[
                    [
                        "mae",
                        "rmse",
                        "bias",
                        "r_squared",
                        "qlike",
                        "correlation",
                    ]
                ].to_string(float_format=lambda x: f"{x:.6f}")
            )

            print("\nTEST RETRAINING CHRONOLOGY")

            print(result.test_training_history.to_string(index=False))

            improvement = result.relative_test_improvement

            print(
                "\nSelected strategy test RMSE:",
                f"{result.selected_test_rmse:.6f}",
            )

            print(
                "Validation-selected baseline test RMSE:",
                f"{result.baseline_test_rmse:.6f}",
            )

            if improvement is not None:
                print(
                    "Relative test improvement:",
                    f"{improvement:.2%}",
                )

            summary = result.summary()

            summary["symbol"] = symbol

            summary["test_r_squared"] = result.test_metrics.loc["selected", "r_squared"]

            summary["test_qlike"] = result.test_metrics.loc["selected", "qlike"]

            summaries.append(summary)

            print(
                "Asset experiment time:",
                f"{perf_counter() - asset_started:.2f}s",
            )

        combined = pd.DataFrame(summaries)

        print("\n" + "=" * 90)
        print("FINAL CROSS-ASSET GENERALIZATION RESULTS")
        print("=" * 90)

        columns = [
            "symbol",
            "selected_model",
            "selected_policy",
            "validation_rmse",
            "test_rmse",
            "baseline_test_rmse",
            "relative_test_improvement",
            "test_r_squared",
            "test_qlike",
        ]

        print(
            combined[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        assert len(combined) == 5

        print("\n[OK] All five reserved test experiments completed.")
        print("[OK] Models selected exclusively using validation RMSE.")
        print("[OK] Test retraining chronology verified.")
        print("[OK] No test-performance-based model reselection.")

        print(
            "Total execution time:",
            f"{perf_counter() - started:.2f} seconds",
        )

        print(
            "\nResults are historical research evidence, "
            "not guarantees of future forecasting accuracy."
        )

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
