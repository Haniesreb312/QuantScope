"""Validation-based model selection and reserved-period evaluation."""

from dataclasses import dataclass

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
from quantscope.ml.metrics import (
    compare_volatility_forecasts,
)
from quantscope.ml.models import (
    MODEL_NAMES,
    fit_all_volatility_models,
    fit_volatility_model,
    predict_volatility_models,
)
from quantscope.ml.selection import (
    ForecastSelection,
    rank_forecast_candidates,
    select_forecast_candidate,
)
from quantscope.ml.splitting import (
    DatasetPartition,
    split_volatility_dataset,
)
from quantscope.ml.walk_forward import (
    WalkForwardConfig,
    evaluate_walk_forward,
)


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Selected forecasting strategy and held-out evaluation results."""

    config: MLConfig
    selection: ForecastSelection
    validation_candidates: pd.DataFrame
    test_actual: pd.Series
    test_forecasts: pd.DataFrame
    test_metrics: pd.DataFrame
    test_training_history: pd.DataFrame
    best_validation_baseline: ForecastSelection

    @property
    def test_observation_count(self) -> int:
        return len(self.test_actual)

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test_actual.index[0]

    @property
    def test_end(self) -> pd.Timestamp:
        return self.test_actual.index[-1]

    @property
    def selected_test_rmse(self) -> float:
        return float(self.test_metrics.loc["selected", "rmse"])

    @property
    def baseline_test_rmse(self) -> float:
        return float(self.test_metrics.loc["validation_selected_baseline", "rmse"])

    @property
    def relative_test_improvement(self) -> float | None:
        baseline = self.baseline_test_rmse

        if baseline == 0.0:
            return None

        return 1.0 - self.selected_test_rmse / baseline

    def summary(self) -> dict:
        return {
            "selected_model": self.selection.model,
            "selected_policy": self.selection.policy,
            "validation_rmse": self.selection.validation_rmse,
            "candidate_count": self.selection.candidate_count,
            "baseline_model": self.best_validation_baseline.model,
            "baseline_policy": self.best_validation_baseline.policy,
            "test_start": self.test_start.date().isoformat(),
            "test_end": self.test_end.date().isoformat(),
            "test_observations": self.test_observation_count,
            "test_rmse": self.selected_test_rmse,
            "baseline_test_rmse": self.baseline_test_rmse,
            "relative_test_improvement": self.relative_test_improvement,
            "forecast_horizon": self.config.forecast_horizon,
        }


def collect_validation_candidates(
    prices: pd.Series,
    config: MLConfig | None = None,
    *,
    retrain_interval: int = 21,
    rolling_train_samples: int = 504,
) -> pd.DataFrame:
    """Evaluate all candidate strategies using validation data only."""
    current = MLConfig() if config is None else config

    dataset = build_volatility_dataset(prices, current)
    split = split_volatility_dataset(dataset)

    baseline = build_baseline_forecasts(
        prices,
        split.validation.X.index,
        split.train.y,
        current,
    )

    models = fit_all_volatility_models(
        split.train,
        current,
    )

    predictions = predict_volatility_models(
        models,
        split.validation.X,
    )

    fixed_metrics = compare_volatility_forecasts(
        split.validation.y,
        baseline.join(predictions),
    )

    policies = {"fixed": fixed_metrics}

    for policy in ("expanding", "rolling"):
        result = evaluate_walk_forward(
            prices,
            current,
            WalkForwardConfig(
                window_type=policy,
                retrain_interval=retrain_interval,
                rolling_train_samples=rolling_train_samples,
            ),
        )

        policies[policy] = result.metrics

    candidates = []

    for policy, metrics in policies.items():
        frame = metrics.reset_index()
        frame.insert(0, "policy", policy)
        candidates.append(frame)

    return rank_forecast_candidates(pd.concat(candidates, ignore_index=True))


def _eligible_training(
    dataset: VolatilityDataset,
    origin: pd.Timestamp,
    policy: str,
    rolling_train_samples: int,
) -> DatasetPartition:
    """Select training labels observable before the forecast origin."""
    eligible = (dataset.X.index < origin) & (pd.DatetimeIndex(dataset.target_end_dates) < origin)

    dates = dataset.X.index[eligible]

    if policy == "rolling":
        dates = dates[-rolling_train_samples:]

    if len(dates) < dataset.config.min_train_samples:
        raise ValueError("Insufficient eligible training observations.")

    result = DatasetPartition(
        X=dataset.X.loc[dates].copy(),
        y=dataset.y.loc[dates].copy(),
        target_end_dates=dataset.target_end_dates.loc[dates].copy(),
    )

    if result.final_target_date >= origin:
        raise ValueError("Training target leakage detected.")

    return result


def _evaluate_selected_policy(
    prices: pd.Series,
    dataset: VolatilityDataset,
    evaluation: DatasetPartition,
    selection: ForecastSelection,
    retrain_interval: int,
    rolling_train_samples: int,
) -> tuple[pd.Series, pd.DataFrame]:
    """Evaluate a predetermined model and retraining policy."""
    if selection.model not in BASELINE_NAMES + MODEL_NAMES:
        raise ValueError("Unsupported selected model.")

    if selection.policy not in ("fixed", "expanding", "rolling"):
        raise ValueError("Unsupported selected training policy.")

    interval = evaluation.sample_count if selection.policy == "fixed" else retrain_interval

    fold_count = (evaluation.sample_count + interval - 1) // interval

    if fold_count > 100:
        raise ValueError("Test evaluation fold limit exceeded.")

    forecasts = []
    history = []

    for position in range(
        0,
        evaluation.sample_count,
        interval,
    ):
        X = evaluation.X.iloc[position : position + interval]

        origin = X.index[0]

        training = _eligible_training(
            dataset,
            origin,
            selection.policy,
            rolling_train_samples,
        )

        if selection.model in BASELINE_NAMES:
            baseline = build_baseline_forecasts(
                prices,
                X.index,
                training.y,
                dataset.config,
            )

            prediction = baseline[selection.model]
        else:
            model = fit_volatility_model(
                selection.model,
                training,
                dataset.config,
            )

            prediction = model.predict(X)

        forecasts.append(prediction)

        history.append(
            {
                "fold": len(history) + 1,
                "model": selection.model,
                "policy": selection.policy,
                "training_start": training.start_date,
                "training_end": training.end_date,
                "training_target_end": training.final_target_date,
                "training_samples": training.sample_count,
                "prediction_start": origin,
                "prediction_end": X.index[-1],
                "prediction_count": len(X),
            }
        )

    combined = pd.concat(forecasts)

    if not combined.index.equals(evaluation.y.index):
        raise ValueError("Test prediction alignment failed.")

    return combined, pd.DataFrame(history)


def run_volatility_experiment(
    prices: pd.Series,
    config: MLConfig | None = None,
    *,
    retrain_interval: int = 21,
    rolling_train_samples: int = 504,
) -> ExperimentResult:
    """Select forecasting strategies on validation and evaluate on test.

    Test labels are never used to rank or select candidates.

    During periodic test retraining, earlier test labels become
    eligible only after their full target windows have ended.
    """
    current = MLConfig() if config is None else config

    policy_config = WalkForwardConfig(
        window_type="rolling",
        retrain_interval=retrain_interval,
        rolling_train_samples=rolling_train_samples,
    )

    dataset = build_volatility_dataset(prices, current)
    split = split_volatility_dataset(dataset)

    candidates = collect_validation_candidates(
        prices,
        current,
        retrain_interval=policy_config.retrain_interval,
        rolling_train_samples=policy_config.rolling_train_samples,
    )

    selection = select_forecast_candidate(candidates)

    baseline_candidates = candidates.loc[candidates["model"].isin(BASELINE_NAMES)]

    baseline_selection = select_forecast_candidate(baseline_candidates)

    selected, selected_history = _evaluate_selected_policy(
        prices,
        dataset,
        split.test,
        selection,
        policy_config.retrain_interval,
        policy_config.rolling_train_samples,
    )

    if (
        selection.model == baseline_selection.model
        and selection.policy == baseline_selection.policy
    ):
        baseline = selected.copy()
    else:
        baseline, _ = _evaluate_selected_policy(
            prices,
            dataset,
            split.test,
            baseline_selection,
            policy_config.retrain_interval,
            policy_config.rolling_train_samples,
        )

    static_baselines = build_baseline_forecasts(
        prices,
        split.test.X.index,
        _eligible_training(
            dataset,
            split.test.start_date,
            "fixed",
            rolling_train_samples,
        ).y,
        current,
    )

    forecasts = static_baselines.copy()

    forecasts["selected"] = selected
    forecasts["validation_selected_baseline"] = baseline

    if not np.isfinite(forecasts.to_numpy()).all():
        raise ValueError("Test forecasts must be finite.")

    metrics = compare_volatility_forecasts(
        split.test.y,
        forecasts,
    )

    if not (selected_history["training_target_end"] < selected_history["prediction_start"]).all():
        raise ValueError("Invalid test training chronology.")

    if int(selected_history["prediction_count"].sum()) != split.test.sample_count:
        raise ValueError("Test fold counts do not reconcile.")

    return ExperimentResult(
        config=current,
        selection=selection,
        validation_candidates=candidates,
        test_actual=split.test.y.copy(),
        test_forecasts=forecasts,
        test_metrics=metrics,
        test_training_history=selected_history,
        best_validation_baseline=baseline_selection,
    )
