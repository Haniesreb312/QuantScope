"""Compare statistical and supervised volatility forecasting models."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.ml.baselines import (
    BASELINE_NAMES,
    build_baseline_forecasts,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.metrics import compare_volatility_forecasts
from quantscope.ml.models import (
    MODEL_NAMES,
    fit_all_volatility_models,
    predict_volatility_models,
)
from quantscope.ml.splitting import split_volatility_dataset

SYMBOLS = ["SPY", "AAPL", "NVDA", "GLD", "TLT"]


def main() -> int:
    """Compare six forecasting methods on validation observations."""
    started = perf_counter()

    config = MLConfig()

    print("=" * 90)
    print("QUANTSCOPE - MACHINE LEARNING VOLATILITY FORECASTING")
    print("=" * 90)

    print("Forecast horizon:", config.forecast_horizon)
    print("Random seed:", config.random_seed)
    print("Evaluation: VALIDATION ONLY")
    print("Model selection metric: RMSE")
    print("Training target transform: log1p")

    try:
        matrix = get_price_matrix(
            SYMBOLS,
            date(2020, 1, 1),
            date(2025, 1, 1),
            price_field=config.price_field,
        )

        summaries = []
        improvements = []

        for symbol in SYMBOLS:
            asset_started = perf_counter()

            prices = matrix[symbol]

            dataset = build_volatility_dataset(
                prices,
                config,
            )

            split = split_volatility_dataset(dataset)

            assert split.train.final_target_date < split.validation.start_date

            baseline_forecasts = build_baseline_forecasts(
                prices,
                split.validation.X.index,
                split.train.y,
                config,
            )

            training_started = perf_counter()

            models = fit_all_volatility_models(
                split.train,
                config,
            )

            training_time = perf_counter() - training_started

            ml_forecasts = predict_volatility_models(
                models,
                split.validation.X,
            )

            combined = baseline_forecasts.join(ml_forecasts)

            assert combined.shape == (
                split.validation.sample_count,
                6,
            )

            assert np.isfinite(combined.to_numpy()).all()

            assert (combined.to_numpy() >= 0.0).all()

            assert combined.index.equals(split.validation.y.index)

            results = compare_volatility_forecasts(
                split.validation.y,
                combined,
            )

            baseline_results = results.loc[list(BASELINE_NAMES)].sort_values("rmse")

            ml_results = results.loc[list(MODEL_NAMES)].sort_values("rmse")

            best_baseline = baseline_results.index[0]

            best_ml = ml_results.index[0]

            baseline_rmse = float(baseline_results.iloc[0]["rmse"])

            ml_rmse = float(ml_results.iloc[0]["rmse"])

            improvement = 100.0 * (1.0 - ml_rmse / baseline_rmse) if baseline_rmse > 0.0 else None

            print("\n" + "=" * 90)
            print(f"ASSET: {symbol}")
            print("=" * 90)

            print("Training samples:", split.train.sample_count)

            print(
                "Validation samples:",
                split.validation.sample_count,
            )

            print(
                "Training target availability:",
                split.train.final_target_date.date(),
            )

            print(
                "Validation begins:",
                split.validation.start_date.date(),
            )

            print(
                "ML training time:",
                f"{training_time:.3f} seconds",
            )

            print("\nVALIDATION PERFORMANCE")

            print(
                results[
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

            print("\nBest baseline:", best_baseline)
            print("Best ML model:", best_ml)
            print("Overall winner:", results.index[0])

            if improvement is not None:
                print(
                    "Best ML RMSE improvement:",
                    f"{improvement:.2f}%",
                )

            print("\nLATEST HISTORICAL ML FORECASTS")

            latest = predict_volatility_models(
                models,
                dataset.latest_features,
            )

            print(
                "Forecast origin:",
                latest.index[0].date(),
            )

            for model in latest.columns:
                print(f"{model:25s} {latest[model].iloc[0]:.4%}")

            print(
                "\nAsset experiment time:",
                f"{perf_counter() - asset_started:.3f}s",
            )

            summary = results.reset_index()

            summary.insert(
                0,
                "symbol",
                symbol,
            )

            summaries.append(summary)

            improvements.append(
                {
                    "symbol": symbol,
                    "best_baseline": best_baseline,
                    "best_ml": best_ml,
                    "baseline_rmse": baseline_rmse,
                    "ml_rmse": ml_rmse,
                    "improvement_pct": improvement,
                    "overall_winner": results.index[0],
                }
            )

        all_results = pd.concat(
            summaries,
            ignore_index=True,
        )

        comparison = pd.DataFrame(improvements)

        print("\n" + "=" * 90)
        print("COMPLETE CROSS-ASSET MODEL COMPARISON")
        print("=" * 90)

        print(
            all_results[
                [
                    "symbol",
                    "model",
                    "mae",
                    "rmse",
                    "r_squared",
                    "qlike",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        print("\nBEST MODEL COMPARISON")

        print(
            comparison.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        ml_wins = int(comparison["overall_winner"].isin(MODEL_NAMES).sum())

        print(
            "\nML models outperform baselines on:",
            f"{ml_wins}/{len(SYMBOLS)} assets",
        )

        assert len(all_results) == 30

        assert len(comparison) == 5

        print("\n[OK] All 30 experiments completed.")
        print("[OK] All six forecasting methods evaluated.")
        print("[OK] Test partition remains unevaluated.")

        print(
            "Total execution time:",
            f"{perf_counter() - started:.2f} seconds",
        )

        print("\nHistorical research forecasts are not live market predictions.")

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
