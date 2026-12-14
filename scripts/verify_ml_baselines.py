"""Verify statistical volatility forecasts against historical market data."""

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
from quantscope.ml.splitting import split_volatility_dataset

SYMBOLS = ["SPY", "AAPL", "NVDA", "GLD", "TLT"]


def main() -> int:
    """Evaluate baseline forecasts on chronological validation data."""
    started = perf_counter()

    config = MLConfig()

    print("=" * 80)
    print("QUANTSCOPE - STATISTICAL VOLATILITY FORECASTING")
    print("=" * 80)

    print("Forecast horizon:", config.forecast_horizon)
    print("Annualization:", config.periods_per_year)
    print("EWMA decay:", config.ewma_decay)
    print("Evaluation partition: VALIDATION ONLY")

    try:
        matrix = get_price_matrix(
            SYMBOLS,
            date(2020, 1, 1),
            date(2025, 1, 1),
            price_field=config.price_field,
        )

        all_results = []

        for symbol in SYMBOLS:
            prices = matrix[symbol]

            dataset = build_volatility_dataset(
                prices,
                config,
            )

            split = split_volatility_dataset(dataset)

            assert split.train.final_target_date < split.validation.start_date

            forecasts = build_baseline_forecasts(
                prices,
                split.validation.X.index,
                split.train.y,
                config,
            )

            metrics = compare_volatility_forecasts(
                split.validation.y,
                forecasts,
            )

            assert len(metrics) == 3

            assert forecasts.index.equals(split.validation.y.index)

            assert np.isfinite(forecasts.to_numpy()).all()

            assert (forecasts.to_numpy() >= 0.0).all()

            print("\n" + "=" * 80)
            print(f"ASSET: {symbol}")
            print("=" * 80)

            print("Historical observations:", len(prices))

            print(
                "Training observations:",
                split.train.sample_count,
            )

            print(
                "Validation observations:",
                split.validation.sample_count,
            )

            print(
                "Validation period:",
                split.validation.start_date.date(),
                "to",
                split.validation.end_date.date(),
            )

            columns = [
                "mae",
                "rmse",
                "bias",
                "r_squared",
                "qlike",
                "correlation",
            ]

            print("\nBASELINE PERFORMANCE")

            print(metrics[columns].to_string(float_format=lambda x: f"{x:.6f}"))

            print(
                "\nBest baseline by validation RMSE:",
                metrics.index[0],
            )

            latest = build_baseline_forecasts(
                prices,
                dataset.latest_features.index,
                split.train.y,
                config,
            )

            print("\nLATEST HISTORICAL FORECAST")

            print(
                "Forecast origin:",
                latest.index[0].date(),
            )

            for model in latest.columns:
                value = latest[model].iloc[0]

                print(f"{model:25s} {value:.4%}")

            summary = metrics.reset_index()

            summary.insert(0, "symbol", symbol)

            all_results.append(summary)

        combined = pd.concat(
            all_results,
            ignore_index=True,
        )

        print("\n" + "=" * 80)
        print("CROSS-ASSET BASELINE SUMMARY")
        print("=" * 80)

        print(
            combined[
                [
                    "symbol",
                    "model",
                    "mae",
                    "rmse",
                    "qlike",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        best = combined.sort_values("rmse").groupby("symbol", sort=False).first()

        print("\nBEST BASELINE PER ASSET")

        print(best[["model", "rmse", "qlike"]].to_string(float_format=lambda x: f"{x:.6f}"))

        assert len(combined) == 15

        print("\n[OK] All five assets evaluated.")
        print("[OK] All 15 baseline experiments completed.")
        print("[OK] Test-set forecasts remain unevaluated.")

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
