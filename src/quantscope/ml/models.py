"""Supervised machine learning models for volatility forecasting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from quantscope.ml.config import MLConfig
from quantscope.ml.features import feature_names
from quantscope.ml.splitting import DatasetPartition

MODEL_NAMES = (
    "ridge",
    "random_forest",
    "gradient_boosting",
)


def _validate_model_name(name: str) -> str:
    """Validate a supported forecasting model name."""
    if not isinstance(name, str) or name not in MODEL_NAMES:
        raise ValueError(f"Unsupported forecasting model: {name!r}.")

    return name


def _validate_features(
    X: pd.DataFrame,
    expected_names: tuple[str, ...],
) -> np.ndarray:
    """Validate model input features and chronological alignment."""
    if not isinstance(X, pd.DataFrame):
        raise ValueError("Model features must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("Model features cannot be empty.")

    if tuple(X.columns) != expected_names:
        raise ValueError("Model feature columns or order do not match.")

    index = X.index

    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Model features require a DatetimeIndex.")

    if (
        index.hasnans
        or index.tz is not None
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Invalid model feature chronology.")

    for dtype in X.dtypes:
        if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
            raise ValueError("Model features must contain real numeric values.")

    values = X.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if not np.isfinite(values).all():
        raise ValueError("Model features must be finite.")

    return values


def _validate_training_partition(
    partition: DatasetPartition,
    config: MLConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate supervised training observations."""
    if not isinstance(partition, DatasetPartition):
        raise ValueError("Training data must be a DatasetPartition.")

    if not isinstance(config, MLConfig):
        raise ValueError("Configuration must be an MLConfig instance.")

    X = _validate_features(
        partition.X,
        feature_names(config),
    )

    if len(X) < config.min_train_samples:
        raise ValueError("Insufficient samples for model training.")

    targets = partition.y

    if not isinstance(targets, pd.Series):
        raise ValueError("Training targets must be a pandas Series.")

    if not targets.index.equals(partition.X.index):
        raise ValueError("Training features and targets must align.")

    if (
        not is_numeric_dtype(targets.dtype)
        or is_bool_dtype(targets.dtype)
        or is_complex_dtype(targets.dtype)
    ):
        raise ValueError("Training targets must contain real numeric values.")

    y = targets.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if not np.isfinite(y).all() or (y < 0.0).any():
        raise ValueError("Training targets must be finite and nonnegative.")

    availability = partition.target_end_dates

    if not isinstance(availability, pd.Series):
        raise ValueError("Training target dates must be a pandas Series.")

    if not availability.index.equals(partition.X.index):
        raise ValueError("Training target availability dates must align.")

    dates = pd.DatetimeIndex(availability)

    if (
        dates.hasnans
        or dates.tz is not None
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or not (dates > partition.X.index).all()
    ):
        raise ValueError("Invalid training target availability dates.")

    return X, y


def create_regressor(
    name: str,
    config: MLConfig | None = None,
):
    """Create an unfitted forecasting estimator."""
    current = MLConfig() if config is None else config

    if not isinstance(current, MLConfig):
        raise ValueError("Configuration must be an MLConfig instance.")

    name = _validate_model_name(name)

    if name == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=10.0)),
            ]
        )

    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=15,
            max_features=0.8,
            random_state=current.random_seed,
            n_jobs=1,
        )

    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=150,
        max_depth=3,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=current.random_seed,
    )


@dataclass(frozen=True, slots=True)
class TrainedVolatilityModel:
    """A fitted model and its financial training metadata."""

    name: str
    config: MLConfig
    estimator: object
    feature_columns: tuple[str, ...]
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    training_target_end: pd.Timestamp
    training_sample_count: int

    def predict(
        self,
        X: pd.DataFrame,
    ) -> pd.Series:
        """Generate nonnegative out-of-sample volatility forecasts."""
        values = _validate_features(
            X,
            self.feature_columns,
        )

        if X.index[0] <= self.training_target_end:
            raise ValueError("Prediction dates must follow training target availability.")

        try:
            with threadpool_limits(limits=1):
                transformed = np.asarray(
                    self.estimator.predict(values),
                    dtype=np.float64,
                )

            if transformed.shape != (len(X),):
                raise ValueError("Unexpected model prediction shape.")

            if not np.isfinite(transformed).all():
                raise ValueError("Transformed predictions must be finite.")

            with np.errstate(over="raise", invalid="raise"):
                predictions = np.maximum(
                    np.expm1(transformed),
                    0.0,
                )

        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Volatility prediction failed.") from exc

        if not np.isfinite(predictions).all():
            raise ValueError("Volatility predictions must be finite.")

        return pd.Series(
            predictions,
            index=X.index,
            name=self.name,
            dtype="float64",
        )


def fit_volatility_model(
    name: str,
    training: DatasetPartition,
    config: MLConfig | None = None,
) -> TrainedVolatilityModel:
    """Fit a forecasting model using only the supplied training partition."""
    current = MLConfig() if config is None else config

    name = _validate_model_name(name)

    X, y = _validate_training_partition(
        training,
        current,
    )

    estimator = create_regressor(
        name,
        current,
    )

    transformed_targets = np.log1p(y)

    with threadpool_limits(limits=1):
        estimator.fit(
            X,
            transformed_targets,
        )

    return TrainedVolatilityModel(
        name=name,
        config=current,
        estimator=estimator,
        feature_columns=feature_names(current),
        training_start=training.start_date,
        training_end=training.end_date,
        training_target_end=training.final_target_date,
        training_sample_count=training.sample_count,
    )


def fit_all_volatility_models(
    training: DatasetPartition,
    config: MLConfig | None = None,
) -> dict[str, TrainedVolatilityModel]:
    """Fit all supported forecasting models."""
    current = MLConfig() if config is None else config

    return {
        name: fit_volatility_model(
            name,
            training,
            current,
        )
        for name in MODEL_NAMES
    }


def predict_volatility_models(
    models: dict[str, TrainedVolatilityModel],
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Generate aligned forecasts from fitted models."""
    if not isinstance(models, dict) or not models:
        raise ValueError("At least one trained model is required.")

    predictions = {}

    for name, model in models.items():
        if not isinstance(model, TrainedVolatilityModel):
            raise ValueError("Invalid trained volatility model.")

        if name != model.name:
            raise ValueError("Forecast model names do not match.")

        predictions[name] = model.predict(X)

    return pd.DataFrame(
        predictions,
        index=X.index,
        dtype="float64",
    )
