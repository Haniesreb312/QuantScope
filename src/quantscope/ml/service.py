"""Application-facing financial volatility forecasting services."""

from dataclasses import dataclass
from datetime import date
from numbers import Integral

import numpy as np
import pandas as pd

from quantscope.analytics.market_data import (
    get_price_matrix,
    normalize_symbols,
)
from quantscope.ml.baselines import (
    BASELINE_NAMES,
    build_baseline_forecasts,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.experiment import (
    ExperimentResult,
    run_volatility_experiment,
)
from quantscope.ml.models import (
    MODEL_NAMES,
    TrainedVolatilityModel,
    fit_volatility_model,
)
from quantscope.ml.splitting import DatasetPartition

SUPPORTED_FORECAST_MODELS = BASELINE_NAMES + MODEL_NAMES


@dataclass(frozen=True, slots=True)
class VolatilityForecastResult:
    """Latest historical volatility forecast and training metadata."""

    symbol: str
    config: MLConfig
    model_name: str
    forecast_origin: pd.Timestamp
    forecast_volatility: float
    historical_start: pd.Timestamp
    historical_end: pd.Timestamp
    historical_observation_count: int
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    training_target_end: pd.Timestamp
    training_sample_count: int
    training_window: int | None
    baseline_forecasts: pd.Series
    trained_model: TrainedVolatilityModel | None

    @property
    def forecast_percentage(self) -> float:
        return self.forecast_volatility * 100.0

    @property
    def is_machine_learning(self) -> bool:
        return self.model_name in MODEL_NAMES

    def summary(self) -> dict:
        """Return JSON-compatible forecasting results."""
        return {
            "symbol": self.symbol,
            "model": self.model_name,
            "is_machine_learning": self.is_machine_learning,
            "forecast_origin": self.forecast_origin.date().isoformat(),
            "forecast_horizon": self.config.forecast_horizon,
            "periods_per_year": self.config.periods_per_year,
            "forecast_volatility": self.forecast_volatility,
            "forecast_percentage": self.forecast_percentage,
            "price_field": self.config.price_field,
            "historical_start": self.historical_start.date().isoformat(),
            "historical_end": self.historical_end.date().isoformat(),
            "historical_observations": self.historical_observation_count,
            "training_start": self.training_start.date().isoformat(),
            "training_end": self.training_end.date().isoformat(),
            "training_target_end": (self.training_target_end.date().isoformat()),
            "training_samples": self.training_sample_count,
            "training_window": self.training_window,
            "baseline_forecasts": {
                name: float(value) for name, value in self.baseline_forecasts.items()
            },
            "historical_research_only": True,
        }


def _validate_config(config: MLConfig | None) -> MLConfig:
    current = MLConfig() if config is None else config

    if not isinstance(current, MLConfig):
        raise ValueError("Configuration must be an MLConfig instance.")

    return current


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError("Asset symbol must be a string.")

    if not symbol.strip():
        raise ValueError("Asset symbol must not be empty.")

    return normalize_symbols([symbol])[0]


def _validate_training_window(
    training_window: int | None,
    config: MLConfig,
) -> int | None:
    if training_window is None:
        return None

    if (
        isinstance(training_window, (bool, np.bool_))
        or not isinstance(training_window, Integral)
        or not config.min_train_samples <= training_window <= 50_000
    ):
        raise ValueError("Invalid forecasting training window.")

    return int(training_window)


def forecast_volatility(
    prices: pd.Series,
    config: MLConfig | None = None,
    *,
    symbol: str,
    model_name: str = "ewma",
    training_window: int | None = 504,
) -> VolatilityForecastResult:
    """Generate a forecast from the latest available closing price.

    A finite training window uses the most recent eligible labels.
    None uses all eligible historical labels.

    Labels must become observable strictly before the forecast origin.

    This operation refits at the latest origin. It does not reproduce
    the exact estimator or retraining schedule of a historical experiment.
    """
    current = _validate_config(config)
    asset = _validate_symbol(symbol)

    if not isinstance(model_name, str) or model_name not in SUPPORTED_FORECAST_MODELS:
        raise ValueError("Unsupported volatility forecasting model.")

    window = _validate_training_window(
        training_window,
        current,
    )

    dataset = build_volatility_dataset(prices, current)

    latest = dataset.latest_features
    origin = latest.index[0]

    eligible = dataset.target_end_dates[dataset.target_end_dates < origin].index

    if window is not None:
        eligible = eligible[-window:]

    if len(eligible) < current.min_train_samples:
        raise ValueError("Insufficient eligible labels for the latest forecast.")

    training = DatasetPartition(
        X=dataset.X.loc[eligible].copy(),
        y=dataset.y.loc[eligible].copy(),
        target_end_dates=(dataset.target_end_dates.loc[eligible].copy()),
    )

    if training.final_target_date >= origin:
        raise ValueError("Latest forecast training label leakage detected.")

    baselines = (
        build_baseline_forecasts(
            prices,
            latest.index,
            training.y,
            current,
        )
        .iloc[0]
        .copy()
    )

    trained_model = None

    if model_name in MODEL_NAMES:
        trained_model = fit_volatility_model(
            model_name,
            training,
            current,
        )

        prediction = float(trained_model.predict(latest).iloc[0])
    else:
        prediction = float(baselines[model_name])

    if not np.isfinite(prediction) or prediction < 0.0:
        raise ValueError("Invalid volatility forecast.")

    return VolatilityForecastResult(
        symbol=asset,
        config=current,
        model_name=model_name,
        forecast_origin=origin,
        forecast_volatility=prediction,
        historical_start=dataset.historical_start,
        historical_end=dataset.historical_end,
        historical_observation_count=(dataset.historical_observation_count),
        training_start=training.start_date,
        training_end=training.end_date,
        training_target_end=training.final_target_date,
        training_sample_count=training.sample_count,
        training_window=window,
        baseline_forecasts=baselines,
        trained_model=trained_model,
    )


def forecast_market_volatility(
    symbol: str,
    start: date,
    end: date,
    config: MLConfig | None = None,
    *,
    model_name: str = "ewma",
    training_window: int | None = 504,
) -> VolatilityForecastResult:
    """Retrieve historical database prices and generate a forecast."""
    current = _validate_config(config)
    asset = _validate_symbol(symbol)

    prices = get_price_matrix(
        [asset],
        start,
        end,
        price_field=current.price_field,
    )[asset]

    return forecast_volatility(
        prices,
        current,
        symbol=asset,
        model_name=model_name,
        training_window=training_window,
    )


def research_market_volatility(
    symbol: str,
    start: date,
    end: date,
    config: MLConfig | None = None,
    *,
    retrain_interval: int = 21,
    rolling_train_samples: int = 504,
) -> ExperimentResult:
    """Run validation selection and reserved testing on database prices."""
    current = _validate_config(config)
    asset = _validate_symbol(symbol)

    prices = get_price_matrix(
        [asset],
        start,
        end,
        price_field=current.price_field,
    )[asset]

    return run_volatility_experiment(
        prices,
        current,
        retrain_interval=retrain_interval,
        rolling_train_samples=rolling_train_samples,
    )
