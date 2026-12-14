"""Compare fixed and periodically retrained volatility forecasts."""

from datetime import date
from time import perf_counter

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.ml.baselines import build_baseline_forecasts
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.metrics import compare_volatility_forecasts
from quantscope.ml.models import (
    MODEL_NAMES,
    fit_all_volatility_models,
    predict_volatility_models,
)
from quantscope.ml.splitting import split_volatility_dataset
from quantscope.ml.walk_forward import (
    WalkForwardConfig,
    evaluate_walk_forward,
)

SYMBOLS = ["SPY", "AAPL", "NVDA", "GLD", "TLT"]


def evaluate_fixed(prices, config):
    """Evaluate models trained once at the original training boundary."""
    dataset = build_volatility_dataset(prices, config)
    split = split_volatility_dataset(dataset)

    baselines = build_baseline_forecasts(
        prices,
        split.validation.X.index,
        split.train.y,
        config,
    )

    models = fit_all_volatility_models(
        split.train,
        config,
    )

    predictions = predict_volatility_models(
        models,
        split.validation.X,
    )

    forecasts = baselines.join(predictions)

    metrics = compare_volatility_forecasts(
        split.validation.y,
        forecasts,
    )

    return split.validation.y, forecasts, metrics


def main() -> int:
    """Compare training policies using validation data only."""
    started = perf_counter()
    config = MLConfig()

    print("=" * 90)
    print("QUANTSCOPE - WALK-FORWARD VOLATILITY FORECASTING")
    print("=" * 90)
    print("Evaluation: VALIDATION ONLY")
    print("Forecast horizon:", config.forecast_horizon)
    print("Retraining interval: 21 observations")
    print("Rolling training window: 504 observations")
    print("Selection metric: RMSE")

    try:
        matrix = get_price_matrix(
            SYMBOLS,
            date(2020, 1, 1),
            date(2025, 1, 1),
            price_field=config.price_field,
        )

        summaries = []
        winners = []

        for symbol in SYMBOLS:
            asset_started = perf_counter()
            prices = matrix[symbol]

            actual, fixed_forecasts, fixed_metrics = evaluate_fixed(
                prices,
                config,
            )

            expanding = evaluate_walk_forward(
                prices,
                config,
                WalkForwardConfig(
                    window_type="expanding",
                    retrain_interval=21,
                ),
            )

            rolling = evaluate_walk_forward(
                prices,
                config,
                WalkForwardConfig(
                    window_type="rolling",
                    retrain_interval=21,
                    rolling_train_samples=504,
                ),
            )

            pd.testing.assert_series_equal(
                actual,
                expanding.actual,
            )

            pd.testing.assert_series_equal(
                actual,
                rolling.actual,
            )

            assert expanding.fold_count == 11
            assert rolling.fold_count == 11

            for result in (expanding, rolling):
                for fold in result.folds:
                    assert fold.training_target_end < fold.prediction_start

                assert np.isfinite(result.forecasts.to_numpy()).all()

                assert (result.forecasts.to_numpy() >= 0.0).all()

            assert all(fold.training_sample_count == 504 for fold in rolling.folds)

            # Dynamic price-only baselines must be identical.
            for name in ("historical_volatility", "ewma"):
                np.testing.assert_allclose(
                    fixed_forecasts[name],
                    expanding.forecasts[name],
                    rtol=1e-12,
                    atol=1e-12,
                )

                np.testing.assert_allclose(
                    fixed_forecasts[name],
                    rolling.forecasts[name],
                    rtol=1e-12,
                    atol=1e-12,
                )

            print("\n" + "=" * 90)
            print("ASSET:", symbol)
            print("=" * 90)

            print("Validation observations:", len(actual))
            print("Expanding folds:", expanding.fold_count)
            print("Rolling folds:", rolling.fold_count)

            print("\nEXPANDING RETRAINING CHRONOLOGY")
            print(expanding.folds_frame().to_string())

            print("\nROLLING RETRAINING CHRONOLOGY")
            print(rolling.folds_frame().to_string())

            policies = {
                "fixed": fixed_metrics,
                "expanding": expanding.metrics,
                "rolling": rolling.metrics,
            }

            asset_results = []

            for policy, metrics in policies.items():
                frame = metrics.reset_index()

                frame.insert(0, "policy", policy)
                frame.insert(0, "symbol", symbol)

                asset_results.append(frame)
                summaries.append(frame)

            combined = pd.concat(
                asset_results,
                ignore_index=True,
            ).sort_values(
                "rmse",
                kind="stable",
            )

            print("\nCOMPLETE VALIDATION MODEL RANKING")

            print(
                combined[
                    [
                        "policy",
                        "model",
                        "mae",
                        "rmse",
                        "bias",
                        "r_squared",
                        "qlike",
                    ]
                ].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.6f}",
                )
            )

            best = combined.iloc[0]

            best_ml = combined.loc[combined["model"].isin(MODEL_NAMES)].iloc[0]

            best_baseline = combined.loc[~combined["model"].isin(MODEL_NAMES)].iloc[0]

            fixed_best = float(fixed_metrics.iloc[0]["rmse"])

            winner_rmse = float(best["rmse"])

            improvement = 100.0 * (1.0 - winner_rmse / fixed_best) if fixed_best > 0.0 else None

            print("\nOverall winner:", best["model"])
            print("Winning training policy:", best["policy"])

            print("Best ML:", best_ml["model"])
            print("Best ML policy:", best_ml["policy"])

            print("Best baseline:", best_baseline["model"])

            if improvement is not None:
                print(
                    "Improvement over best fixed forecast:",
                    f"{improvement:.2f}%",
                )

            winners.append(
                {
                    "symbol": symbol,
                    "model": best["model"],
                    "policy": best["policy"],
                    "rmse": winner_rmse,
                    "fixed_best_rmse": fixed_best,
                    "improvement_pct": improvement,
                }
            )

            print(
                "Asset experiment time:",
                f"{perf_counter() - asset_started:.2f}s",
            )

        all_results = pd.concat(
            summaries,
            ignore_index=True,
        )

        winner_frame = pd.DataFrame(winners)

        print("\n" + "=" * 90)
        print("CROSS-ASSET WALK-FORWARD SUMMARY")
        print("=" * 90)

        print(
            winner_frame.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        assert len(all_results) == 90

        print("\n[OK] All 90 validation comparisons completed.")
        print("[OK] All retraining folds chronologically verified.")
        print("[OK] Dynamic baselines reconcile across policies.")
        print("[OK] Test-set forecasts remain unevaluated.")

        print(
            "Total execution time:",
            f"{perf_counter() - started:.2f} seconds",
        )

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
