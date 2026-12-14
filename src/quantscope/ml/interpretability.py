"""Interpretability utilities for financial volatility forecasting."""

from numbers import Integral

import numpy as np
import pandas as pd

from quantscope.ml.metrics import evaluate_volatility_forecast
from quantscope.ml.models import TrainedVolatilityModel

MAX_PERMUTATION_REPEATS = 50
MAX_PERMUTATION_PREDICTIONS = 5_000_000


def _validate_model(model: TrainedVolatilityModel) -> None:
    """Validate a fitted forecasting model."""
    if not isinstance(model, TrainedVolatilityModel):
        raise ValueError("A trained volatility model is required.")


def calculate_native_importance(
    model: TrainedVolatilityModel,
) -> pd.DataFrame:
    """Extract native Ridge coefficients or forest feature importance.

    Ridge coefficients describe relationships in standardized feature
    space and transformed target space.

    Random forest importance measures impurity reduction and does not
    establish causal effects.
    """
    _validate_model(model)

    if model.name == "ridge":
        coefficients = np.asarray(
            model.estimator.named_steps["regressor"].coef_,
            dtype=np.float64,
        )

        method = "standardized_coefficient"

    elif model.name == "random_forest":
        coefficients = np.asarray(
            model.estimator.feature_importances_,
            dtype=np.float64,
        )

        method = "impurity_importance"

    else:
        raise ValueError("Native importance is unavailable for this model.")

    if coefficients.shape != (len(model.feature_columns),):
        raise ValueError("Unexpected feature importance dimensions.")

    if not np.isfinite(coefficients).all():
        raise ValueError("Feature importance must be finite.")

    result = pd.DataFrame(
        {
            "feature": model.feature_columns,
            "value": coefficients,
            "absolute_importance": np.abs(coefficients),
            "method": method,
        }
    )

    return result.sort_values(
        "absolute_importance",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)


def calculate_permutation_importance(
    model: TrainedVolatilityModel,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    repeats: int = 5,
    random_seed: int | None = None,
) -> pd.DataFrame:
    """Measure forecast RMSE degradation after feature permutation.

    Evaluation observations must follow all training target dates.

    Permutations are diagnostic experiments rather than realistic
    financial scenarios. Correlated features can substitute for each
    other and affect measured importance.

    The model is not refitted and input observations are not modified.
    """
    _validate_model(model)

    if (
        isinstance(repeats, (bool, np.bool_))
        or not isinstance(repeats, Integral)
        or not 1 <= repeats <= MAX_PERMUTATION_REPEATS
    ):
        raise ValueError("Invalid permutation repeat count.")

    seed = model.config.random_seed if random_seed is None else random_seed

    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, Integral)
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError("Invalid permutation random seed.")

    if not isinstance(X, pd.DataFrame) or len(X) < 2:
        raise ValueError("Permutation importance requires at least two observations.")

    workload = len(X) * len(X.columns) * int(repeats)

    if workload > MAX_PERMUTATION_PREDICTIONS:
        raise ValueError("Permutation importance workload limit exceeded.")

    original_predictions = model.predict(X)

    original_metrics = evaluate_volatility_forecast(
        y,
        original_predictions,
    )

    original_rmse = original_metrics.rmse

    generator = np.random.default_rng(int(seed))

    rows = []

    for feature in model.feature_columns:
        original_values = X[feature].to_numpy(copy=True)

        changes = []

        for _ in range(int(repeats)):
            modified = X.copy(deep=True)

            modified[feature] = generator.permutation(original_values)

            predictions = model.predict(modified)

            metrics = evaluate_volatility_forecast(
                y,
                predictions,
            )

            changes.append(metrics.rmse - original_rmse)

        mean_change = float(np.mean(changes))
        std_change = float(np.std(changes, ddof=0))

        if not np.isfinite([mean_change, std_change]).all():
            raise ValueError("Permutation importance must be finite.")

        rows.append(
            {
                "feature": feature,
                "importance_mean": mean_change,
                "importance_std": std_change,
                "original_rmse": original_rmse,
                "repeats": int(repeats),
            }
        )

    result = pd.DataFrame(rows)

    return result.sort_values(
        "importance_mean",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)
