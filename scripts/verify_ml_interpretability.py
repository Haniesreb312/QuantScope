"""Inspect predictive feature importance using historical market data."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.interpretability import (
    calculate_native_importance,
    calculate_permutation_importance,
)
from quantscope.ml.models import fit_all_volatility_models
from quantscope.ml.splitting import (
    DatasetPartition,
    split_volatility_dataset,
)

SYMBOLS = ["SPY", "TLT"]


def main() -> int:
    """Evaluate native and permutation feature importance."""
    started = perf_counter()

    config = MLConfig()

    print("=" * 85)
    print("QUANTSCOPE - FINANCIAL MODEL INTERPRETABILITY")
    print("=" * 85)

    print("Evaluation: validation observations only")
    print("Training window: 504 eligible observations")
    print("Permutation repeats: 5")
    print("Model reselection: DISABLED")

    try:
        matrix = get_price_matrix(
            SYMBOLS,
            date(2020, 1, 1),
            date(2025, 1, 1),
            price_field=config.price_field,
        )

        summaries = []

        for symbol in SYMBOLS:
            dataset = build_volatility_dataset(
                matrix[symbol],
                config,
            )

            split = split_volatility_dataset(dataset)

            training = DatasetPartition(
                X=split.train.X.iloc[-504:].copy(),
                y=split.train.y.iloc[-504:].copy(),
                target_end_dates=(split.train.target_end_dates.iloc[-504:].copy()),
            )

            assert training.sample_count == 504

            assert training.final_target_date < split.validation.start_date

            models = fit_all_volatility_models(
                training,
                config,
            )

            print("\n" + "=" * 85)
            print("ASSET:", symbol)
            print("=" * 85)

            print("Training samples:", training.sample_count)
            print("Validation samples:", split.validation.sample_count)
            print("Training end:", training.end_date.date())

            for name, model in models.items():
                print("\nMODEL:", name)
                print("-" * 85)

                importance = calculate_permutation_importance(
                    model,
                    split.validation.X,
                    split.validation.y,
                    repeats=5,
                )

                assert len(importance) == dataset.feature_count

                assert np.isfinite(importance["importance_mean"]).all()

                print("\nTOP 10 PERMUTATION IMPORTANCES")

                print(
                    importance[
                        [
                            "feature",
                            "importance_mean",
                            "importance_std",
                        ]
                    ]
                    .head(10)
                    .to_string(
                        index=False,
                        float_format=lambda x: f"{x:.8f}",
                    )
                )

                positive = int((importance["importance_mean"] > 0.0).sum())

                negative = int((importance["importance_mean"] < 0.0).sum())

                print("\nPositive importance features:", positive)
                print("Negative importance features:", negative)

                if name in ("ridge", "random_forest"):
                    native = calculate_native_importance(model)

                    print("\nTOP 10 NATIVE IMPORTANCES")

                    print(
                        native.head(10).to_string(
                            index=False,
                            float_format=lambda x: f"{x:.8f}",
                        )
                    )

                summaries.append(
                    {
                        "symbol": symbol,
                        "model": name,
                        "top_feature": importance.iloc[0]["feature"],
                        "importance": float(importance.iloc[0]["importance_mean"]),
                        "original_rmse": float(importance.iloc[0]["original_rmse"]),
                    }
                )

        summary = pd.DataFrame(summaries)

        print("\n" + "=" * 85)
        print("CROSS-ASSET INTERPRETABILITY SUMMARY")
        print("=" * 85)

        print(
            summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.8f}",
            )
        )

        assert len(summary) == 6

        print("\n[OK] All six models interpreted.")
        print("[OK] All feature importances verified.")
        print("[OK] Test observations excluded from diagnostics.")
        print("[OK] Existing model selections unchanged.")

        print(
            "\nTotal execution time:",
            f"{perf_counter() - started:.2f} seconds",
        )

        print("\nFeature importance describes predictive reliance, not causation.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
