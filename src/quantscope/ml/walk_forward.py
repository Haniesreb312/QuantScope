"""Leakage-safe walk-forward financial volatility forecasting."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from quantscope.ml.baselines import (
    BASELINE_NAMES,
    build_baseline_forecasts,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import (
    VolatilityDataset,
    build_volatility_dataset,
)
from quantscope.ml.metrics import compare_volatility_forecasts
from quantscope.ml.models import (
    MODEL_NAMES,
    fit_volatility_model,
    predict_volatility_models,
)
from quantscope.ml.splitting import (
    DatasetPartition,
    split_volatility_dataset,
)

MAX_WALK_FORWARD_FOLDS = 100
MAX_WALK_FORWARD_MODEL_FITS = 300


def _positive_integer(
    name: str,
    value: object,
    maximum: int,
) -> int:
    """Validate a positive bounded integer."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or not 1 <= value <= maximum
    ):
        raise ValueError(f"{name} must be an integer between 1 and {maximum}.")

    return int(value)


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    """Configuration for periodic model retraining."""

    window_type: str = "expanding"
    retrain_interval: int = 21
    rolling_train_samples: int = 504
    model_names: tuple[str, ...] = MODEL_NAMES

    def __post_init__(self):
        if self.window_type not in ("expanding", "rolling"):
            raise ValueError("Unsupported training window type.")

        interval = _positive_integer(
            "Retraining interval",
            self.retrain_interval,
            5000,
        )

        rolling_samples = _positive_integer(
            "Rolling training samples",
            self.rolling_train_samples,
            50_000,
        )

        if not isinstance(self.model_names, tuple):
            raise ValueError("Model names must be a tuple.")

        if any(not isinstance(name, str) or name not in MODEL_NAMES for name in self.model_names):
            raise ValueError("Unsupported walk-forward model.")

        if len(set(self.model_names)) != len(self.model_names):
            raise ValueError("Walk-forward model names must be unique.")

        object.__setattr__(self, "retrain_interval", interval)
        object.__setattr__(
            self,
            "rolling_train_samples",
            rolling_samples,
        )


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Chronological metadata for one retraining experiment."""

    fold_number: int
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    training_target_end: pd.Timestamp
    training_sample_count: int
    prediction_start: pd.Timestamp
    prediction_end: pd.Timestamp
    prediction_count: int


@dataclass(frozen=True, slots=True)
class WalkForwardForecastResult:
    """Combined out-of-sample forecasts and retraining metadata."""

    config: WalkForwardConfig
    ml_config: MLConfig
    actual: pd.Series
    forecasts: pd.DataFrame
    metrics: pd.DataFrame
    folds: tuple[WalkForwardFold, ...]

    @property
    def fold_count(self) -> int:
        return len(self.folds)

    @property
    def observation_count(self) -> int:
        return len(self.actual)

    @property
    def best_model(self) -> str:
        return str(self.metrics.index[0])

    @property
    def evaluation_start(self) -> pd.Timestamp:
        return self.actual.index[0]

    @property
    def evaluation_end(self) -> pd.Timestamp:
        return self.actual.index[-1]

    def folds_frame(self) -> pd.DataFrame:
        """Return retraining chronology for inspection."""
        return pd.DataFrame(
            [
                {
                    "fold": fold.fold_number,
                    "training_start": fold.training_start,
                    "training_end": fold.training_end,
                    "training_target_end": fold.training_target_end,
                    "training_samples": fold.training_sample_count,
                    "prediction_start": fold.prediction_start,
                    "prediction_end": fold.prediction_end,
                    "prediction_count": fold.prediction_count,
                }
                for fold in self.folds
            ]
        ).set_index("fold")


def _make_training_partition(
    dataset: VolatilityDataset,
    prediction_start: pd.Timestamp,
    config: WalkForwardConfig,
) -> DatasetPartition:
    """Select labels fully observable before a retraining date."""
    safe = (dataset.X.index < prediction_start) & (
        dataset.target_end_dates.to_numpy() < prediction_start.to_datetime64()
    )

    dates = dataset.X.index[safe]

    if config.window_type == "rolling":
        dates = dates[-config.rolling_train_samples :]

    if len(dates) < dataset.config.min_train_samples:
        raise ValueError("Insufficient eligible training samples for walk-forward fold.")

    return DatasetPartition(
        X=dataset.X.loc[dates].copy(),
        y=dataset.y.loc[dates].copy(),
        target_end_dates=dataset.target_end_dates.loc[dates].copy(),
    )


def evaluate_walk_forward(
    prices: pd.Series,
    ml_config: MLConfig | None = None,
    config: WalkForwardConfig | None = None,
) -> WalkForwardForecastResult:
    """Evaluate periodically retrained forecasts on validation dates.

    Test observations are not used for fitting, model selection,
    or forecast evaluation.

    Previously purged observations become eligible for training only
    after their forward labels are fully observable.

    Each fitted model remains fixed until the next retraining date.
    """
    current_ml = MLConfig() if ml_config is None else ml_config

    current = WalkForwardConfig() if config is None else config

    if not isinstance(current, WalkForwardConfig):
        raise ValueError("Configuration must be a WalkForwardConfig.")

    if not isinstance(current_ml, MLConfig):
        raise ValueError("ML configuration must be an MLConfig.")

    if (
        current.window_type == "rolling"
        and current.rolling_train_samples < current_ml.min_train_samples
    ):
        raise ValueError("Rolling window is smaller than minimum training size.")

    dataset = build_volatility_dataset(prices, current_ml)
    split = split_volatility_dataset(dataset)

    validation = split.validation

    fold_count = (
        validation.sample_count + current.retrain_interval - 1
    ) // current.retrain_interval

    if fold_count > MAX_WALK_FORWARD_FOLDS:
        raise ValueError("Walk-forward fold limit exceeded.")

    if fold_count * len(current.model_names) > MAX_WALK_FORWARD_MODEL_FITS:
        raise ValueError("Walk-forward model fit limit exceeded.")

    forecasts = []
    folds = []

    for position in range(
        0,
        validation.sample_count,
        current.retrain_interval,
    ):
        X = validation.X.iloc[position : position + current.retrain_interval]

        prediction_start = X.index[0]

        training = _make_training_partition(
            dataset,
            prediction_start,
            current,
        )

        if training.final_target_date >= prediction_start:
            raise ValueError("Walk-forward training label leakage detected.")

        baseline = build_baseline_forecasts(
            prices,
            X.index,
            training.y,
            current_ml,
        )

        if current.model_names:
            models = {
                name: fit_volatility_model(
                    name,
                    training,
                    current_ml,
                )
                for name in current.model_names
            }

            predictions = predict_volatility_models(models, X)
            combined = baseline.join(predictions)
        else:
            combined = baseline.copy()

        forecasts.append(combined)

        folds.append(
            WalkForwardFold(
                fold_number=len(folds) + 1,
                training_start=training.start_date,
                training_end=training.end_date,
                training_target_end=training.final_target_date,
                training_sample_count=training.sample_count,
                prediction_start=X.index[0],
                prediction_end=X.index[-1],
                prediction_count=len(X),
            )
        )

    combined_forecasts = pd.concat(forecasts, axis=0)

    if not combined_forecasts.index.equals(validation.y.index):
        raise ValueError("Walk-forward forecast alignment failed.")

    expected_columns = BASELINE_NAMES + current.model_names

    if tuple(combined_forecasts.columns) != expected_columns:
        raise ValueError("Unexpected walk-forward model columns.")

    if sum(fold.prediction_count for fold in folds) != len(validation.y):
        raise ValueError("Walk-forward observation counts do not reconcile.")

    metrics = compare_volatility_forecasts(
        validation.y,
        combined_forecasts,
    )

    return WalkForwardForecastResult(
        config=current,
        ml_config=current_ml,
        actual=validation.y.copy(),
        forecasts=combined_forecasts,
        metrics=metrics,
        folds=tuple(folds),
    )
