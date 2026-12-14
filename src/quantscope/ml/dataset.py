"""Supervised financial datasets with explicit target availability dates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantscope.ml.config import MLConfig
from quantscope.ml.features import (
    build_volatility_features,
    feature_names,
    validate_feature_prices,
)
from quantscope.ml.targets import calculate_forward_realized_volatility


@dataclass(frozen=True, slots=True)
class VolatilityDataset:
    """Historical features, labels, and prediction-ready observations."""

    config: MLConfig
    X: pd.DataFrame
    y: pd.Series
    target_end_dates: pd.Series
    inference_features: pd.DataFrame
    historical_start: pd.Timestamp
    historical_end: pd.Timestamp
    historical_observation_count: int

    @property
    def sample_count(self) -> int:
        return len(self.X)

    @property
    def feature_count(self) -> int:
        return len(self.X.columns)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.X.columns)

    @property
    def prediction_ready_count(self) -> int:
        return len(self.inference_features)

    @property
    def first_sample_date(self) -> pd.Timestamp:
        return self.X.index[0]

    @property
    def last_sample_date(self) -> pd.Timestamp:
        return self.X.index[-1]

    @property
    def latest_features(self) -> pd.DataFrame:
        """Return the latest observation as a model-compatible frame."""
        return self.inference_features.iloc[[-1]].copy()

    def to_frame(self) -> pd.DataFrame:
        """Return supervised observations with target availability dates."""
        return self.X.join(self.y).join(self.target_end_dates)


def build_volatility_dataset(
    prices: pd.Series,
    config: MLConfig | None = None,
) -> VolatilityDataset:
    """Build a chronologically aligned volatility forecasting dataset.

    Historical features use data through the feature date.

    Targets use subsequent returns over the forecast horizon.

    Complete feature rows without known targets are retained separately
    for inference rather than being included in supervised training.
    """
    current = MLConfig() if config is None else config

    if not isinstance(current, MLConfig):
        raise ValueError("Configuration must be an MLConfig instance.")

    validated = validate_feature_prices(prices, current)

    current.validate_observation_count(len(validated))

    features = build_volatility_features(
        validated,
        current,
    )

    targets = calculate_forward_realized_volatility(
        validated,
        horizon=current.forecast_horizon,
        periods_per_year=current.periods_per_year,
    )

    target_end_dates = pd.Series(
        validated.index,
        index=validated.index,
        name="target_end_date",
    ).shift(-current.forecast_horizon)

    complete_features = features.notna().all(axis=1)
    available_targets = targets.notna()

    supervised_mask = complete_features & available_targets

    inference_mask = complete_features & ~available_targets

    X = features.loc[supervised_mask].copy()
    y = targets.loc[supervised_mask].copy()

    label_end = target_end_dates.loc[supervised_mask].copy()

    inference = features.loc[inference_mask].copy()

    expected_samples = len(validated) - current.maximum_feature_window - current.forecast_horizon

    if len(X) != expected_samples:
        raise ValueError("Unexpected supervised observation count.")

    if len(inference) != current.forecast_horizon:
        raise ValueError("Unexpected inference observation count.")

    if tuple(X.columns) != feature_names(current):
        raise ValueError("Unexpected feature column structure.")

    if not X.index.equals(y.index):
        raise ValueError("Feature and target dates are misaligned.")

    if not X.index.equals(label_end.index):
        raise ValueError("Target availability dates are misaligned.")

    if label_end.isna().any():
        raise ValueError("Supervised target dates cannot be missing.")

    if not (pd.DatetimeIndex(label_end) > X.index).all():
        raise ValueError("Target dates must follow feature dates.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Supervised features must be finite.")

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Supervised targets must be finite.")

    if (y < 0.0).any():
        raise ValueError("Volatility targets cannot be negative.")

    if not np.isfinite(inference.to_numpy()).all():
        raise ValueError("Inference features must be finite.")

    return VolatilityDataset(
        config=current,
        X=X,
        y=y,
        target_end_dates=label_end,
        inference_features=inference,
        historical_start=validated.index[0],
        historical_end=validated.index[-1],
        historical_observation_count=len(validated),
    )
