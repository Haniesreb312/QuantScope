"""Verify persistence of trained models using real historical prices."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from quantscope.analytics.market_data import get_price_matrix
from quantscope.database.connection import dispose_engine
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.models import fit_all_volatility_models
from quantscope.ml.persistence import (
    inspect_model_artifact,
    load_volatility_model,
    save_volatility_model,
)
from quantscope.ml.splitting import (
    DatasetPartition,
    split_volatility_dataset,
)

SYMBOLS = ["SPY", "TLT"]


def main() -> int:
    """Verify local artifact integrity and prediction reproduction."""
    started = perf_counter()

    config = MLConfig()

    print("=" * 85)
    print("QUANTSCOPE - MODEL PERSISTENCE VERIFICATION")
    print("=" * 85)

    print("Artifacts: locally generated and trusted")
    print("Evaluation: validation observations")
    print("Training window: 504 observations")

    try:
        matrix = get_price_matrix(
            SYMBOLS,
            date(2020, 1, 1),
            date(2025, 1, 1),
            price_field=config.price_field,
        )

        summaries = []

        with TemporaryDirectory(prefix="quantscope-ml-") as temporary:
            root = Path(temporary)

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

                models = fit_all_volatility_models(
                    training,
                    config,
                )

                print("\n" + "=" * 85)
                print("ASSET:", symbol)
                print("=" * 85)

                for name, model in models.items():
                    destination = root / f"{symbol.lower()}_{name}"

                    original = model.predict(split.validation.X)

                    save_started = perf_counter()

                    save_volatility_model(
                        model,
                        destination,
                    )

                    save_time = perf_counter() - save_started

                    metadata = inspect_model_artifact(destination)

                    load_started = perf_counter()

                    restored = load_volatility_model(
                        destination,
                        trusted=True,
                    )

                    load_time = perf_counter() - load_started

                    reproduced = restored.predict(split.validation.X)

                    pd.testing.assert_series_equal(
                        original,
                        reproduced,
                        check_exact=True,
                    )

                    maximum_difference = float((original - reproduced).abs().max())

                    latest_original = model.predict(dataset.latest_features)

                    latest_restored = restored.predict(dataset.latest_features)

                    pd.testing.assert_series_equal(
                        latest_original,
                        latest_restored,
                        check_exact=True,
                    )

                    size_kib = metadata["model_size_bytes"] / 1024

                    print("\nMODEL:", name)
                    print("-" * 85)

                    print(
                        "Artifact size:",
                        f"{size_kib:.2f} KiB",
                    )

                    print(
                        "SHA-256:",
                        metadata["sha256"],
                    )

                    print(
                        "Save time:",
                        f"{save_time:.6f}s",
                    )

                    print(
                        "Load time:",
                        f"{load_time:.6f}s",
                    )

                    print(
                        "Maximum prediction difference:",
                        maximum_difference,
                    )

                    print(
                        "Latest historical forecast:",
                        f"{latest_restored.iloc[0]:.4%}",
                    )

                    print("[OK] Exact prediction reproduction.")

                    summaries.append(
                        {
                            "symbol": symbol,
                            "model": name,
                            "size_kib": size_kib,
                            "save_seconds": save_time,
                            "load_seconds": load_time,
                            "max_difference": maximum_difference,
                        }
                    )

        summary = pd.DataFrame(summaries)

        print("\n" + "=" * 85)
        print("MODEL ARTIFACT SUMMARY")
        print("=" * 85)

        print(
            summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        assert len(summary) == 6

        assert (summary["max_difference"] == 0.0).all()

        print("\n[OK] All six artifacts saved and reloaded.")
        print("[OK] All artifact checksums verified.")
        print("[OK] All reproduced predictions are identical.")
        print("[OK] Temporary artifact directories removed.")

        print(
            "\nTotal execution time:",
            f"{perf_counter() - started:.2f} seconds",
        )

        return 0

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
