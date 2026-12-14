"""Command-line interface for QuantScope volatility forecasting."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from quantscope.analytics.exceptions import AnalyticsError
from quantscope.database.connection import dispose_engine
from quantscope.ml.config import MLConfig
from quantscope.ml.persistence import save_volatility_model
from quantscope.ml.service import (
    SUPPORTED_FORECAST_MODELS,
    forecast_market_volatility,
    research_market_volatility,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the financial forecasting command-line interface."""
    parser = argparse.ArgumentParser(
        description="QuantScope historical volatility forecasting.",
    )

    parser.add_argument("--symbol", default="SPY")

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
        "--model",
        choices=SUPPORTED_FORECAST_MODELS,
        default=None,
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=21,
    )

    parser.add_argument(
        "--training-window",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--all-history",
        action="store_true",
    )

    parser.add_argument(
        "--research",
        action="store_true",
    )

    parser.add_argument(
        "--retrain-interval",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--rolling-train-samples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--price-field",
        choices=("adjusted_close", "close"),
        default="adjusted_close",
    )

    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Save a fitted ML model to a new trusted local directory.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
    )

    return parser


def validate_arguments(args):
    """Reject incompatible forecasting and research options."""
    if args.start >= args.end:
        raise ValueError("Start date must precede end date.")

    if args.all_history and args.training_window is not None:
        raise ValueError("Cannot combine --all-history and --training-window.")

    if args.research:
        if (
            args.model is not None
            or args.training_window is not None
            or args.all_history
            or args.save_model is not None
        ):
            raise ValueError(
                "Model, inference training window and artifact options "
                "cannot be combined with --research."
            )
    elif args.retrain_interval is not None or args.rolling_train_samples is not None:
        raise ValueError("Retraining options require --research.")

    if args.save_model is not None and args.model not in (
        "ridge",
        "random_forest",
        "gradient_boosting",
    ):
        raise ValueError("Artifact saving requires an explicit machine learning model.")


def print_forecast(result):
    """Display a human-readable latest volatility forecast."""
    print("=" * 70)
    print("QUANTSCOPE - VOLATILITY FORECAST")
    print("=" * 70)

    print("Symbol:", result.symbol)
    print("Model:", result.model_name)
    print("Forecast origin:", result.forecast_origin.date())
    print("Forecast horizon:", result.config.forecast_horizon)

    print(
        "Annualized forecast volatility:",
        f"{result.forecast_volatility:.6%}",
    )

    print("Training samples:", result.training_sample_count)
    print("Training start:", result.training_start.date())
    print("Training end:", result.training_end.date())

    print(
        "Final training target:",
        result.training_target_end.date(),
    )

    print("\nSTATISTICAL BASELINE FORECASTS")
    print("-" * 70)

    for name, value in result.baseline_forecasts.items():
        print(f"{name:25s} {value:.6%}")

    print("\nHistorical research forecast; not a live market prediction.")


def print_research(result, symbol):
    """Display validation selection and reserved test results."""
    print("=" * 70)
    print("QUANTSCOPE - VOLATILITY FORECASTING RESEARCH")
    print("=" * 70)

    print("Symbol:", symbol)
    print("Selected model:", result.selection.model)
    print("Selected policy:", result.selection.policy)

    print(
        "Validation RMSE:",
        f"{result.selection.validation_rmse:.6f}",
    )

    print("\nVALIDATION CANDIDATES")
    print("-" * 70)

    print(
        result.validation_candidates[["model", "policy", "rmse", "mae", "qlike"]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nRESERVED TEST PERFORMANCE")
    print("-" * 70)

    print(
        result.test_metrics[["rmse", "mae", "bias", "r_squared", "qlike"]].to_string(
            float_format=lambda x: f"{x:.6f}",
        )
    )

    improvement = result.relative_test_improvement

    print(
        "\nRelative test improvement:",
        "Undefined" if improvement is None else f"{improvement:.2%}",
    )

    print(
        "\nModel selection used validation RMSE only. "
        "Historical results do not guarantee future accuracy."
    )


def main(argv=None) -> int:
    """Execute a forecasting or research operation."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        validate_arguments(args)

        config = MLConfig(
            forecast_horizon=args.horizon,
            price_field=args.price_field,
        )

        if args.research:
            interval = 21 if args.retrain_interval is None else args.retrain_interval

            rolling_samples = (
                504 if args.rolling_train_samples is None else args.rolling_train_samples
            )

            result = research_market_volatility(
                args.symbol,
                args.start,
                args.end,
                config,
                retrain_interval=interval,
                rolling_train_samples=rolling_samples,
            )

            if args.json_output:
                payload = result.summary()
                payload["symbol"] = args.symbol.strip().upper()

                print(json.dumps(payload, allow_nan=False))
            else:
                print_research(
                    result,
                    args.symbol.strip().upper(),
                )

        else:
            window = (
                None
                if args.all_history
                else (504 if args.training_window is None else args.training_window)
            )

            result = forecast_market_volatility(
                args.symbol,
                args.start,
                args.end,
                config,
                model_name=args.model or "ewma",
                training_window=window,
            )

            payload = result.summary()

            if args.save_model is not None:
                destination = save_volatility_model(
                    result.trained_model,
                    args.save_model,
                )

                payload["artifact_directory"] = str(destination)

            if args.json_output:
                print(json.dumps(payload, allow_nan=False))
            else:
                print_forecast(result)

                if args.save_model is not None:
                    print(
                        "\nSaved model:",
                        payload["artifact_directory"],
                    )

        return 0

    except (ValueError, AnalyticsError, OSError) as exc:
        print(
            f"Forecasting error: {exc}",
            file=sys.stderr,
        )
        return 1

    finally:
        dispose_engine()


if __name__ == "__main__":
    raise SystemExit(main())
