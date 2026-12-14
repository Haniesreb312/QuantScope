"""Tests for validation selection and reserved-period forecasting."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.baselines import BASELINE_NAMES
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.experiment import (
    collect_validation_candidates,
    run_volatility_experiment,
)
from quantscope.ml.metrics import compare_volatility_forecasts
from quantscope.ml.selection import select_forecast_candidate
from quantscope.ml.splitting import split_volatility_dataset


@pytest.fixture(scope="module")
def prices():
    generator = np.random.default_rng(42)

    count = 599

    volatility = 0.015 + 0.008 * np.sin(np.arange(count) / 30.0)

    returns = generator.normal(
        loc=0.0003,
        scale=volatility,
    )

    return pd.Series(
        np.concatenate(
            [
                [100.0],
                100.0 * np.exp(np.cumsum(returns)),
            ]
        ),
        index=pd.bdate_range(
            "2020-01-02",
            periods=count + 1,
        ),
        name="SPY",
    )


@pytest.fixture(scope="module")
def config():
    return MLConfig(
        forecast_horizon=5,
        feature_windows=(5, 10, 21),
        min_train_samples=100,
        min_evaluation_samples=20,
    )


@pytest.fixture(scope="module")
def split(prices, config):
    return split_volatility_dataset(build_volatility_dataset(prices, config))


@pytest.fixture(scope="module")
def result(prices, config):
    return run_volatility_experiment(
        prices,
        config,
        retrain_interval=63,
        rolling_train_samples=200,
    )


def test_candidate_count(result):
    assert len(result.validation_candidates) == 18

    assert result.selection.candidate_count == 18


def test_candidate_pairs_unique(result):
    assert not result.validation_candidates.duplicated(["model", "policy"]).any()


def test_selection_reconciles(result):
    assert result.selection == select_forecast_candidate(result.validation_candidates)


def test_baseline_selection(result):
    assert result.best_validation_baseline.model in BASELINE_NAMES

    assert result.best_validation_baseline.candidate_count == 9


def test_validation_ranking(result):
    assert result.validation_candidates["rmse"].is_monotonic_increasing


def test_test_dates(result, split):
    assert result.test_forecasts.index.equals(split.test.X.index)

    assert result.test_observation_count == (split.test.sample_count)

    assert result.test_start == split.test.start_date
    assert result.test_end == split.test.end_date


def test_actual_targets(result, split):
    pd.testing.assert_series_equal(
        result.test_actual,
        split.test.y,
    )


def test_no_validation_predictions_in_test(result, split):
    assert result.test_forecasts.index.intersection(split.validation.X.index).empty


def test_forecast_columns(result):
    assert tuple(result.test_forecasts.columns) == (
        BASELINE_NAMES
        + (
            "selected",
            "validation_selected_baseline",
        )
    )


def test_forecasts_finite_and_nonnegative(result):
    values = result.test_forecasts.to_numpy()

    assert np.isfinite(values).all()
    assert (values >= 0.0).all()


def test_metrics_reconcile(result):
    expected = compare_volatility_forecasts(
        result.test_actual,
        result.test_forecasts,
    )

    pd.testing.assert_frame_equal(
        result.test_metrics,
        expected,
    )


def test_selected_rmse(result):
    expected = result.test_metrics.loc["selected", "rmse"]

    assert result.selected_test_rmse == expected


def test_baseline_rmse(result):
    expected = result.test_metrics.loc["validation_selected_baseline", "rmse"]

    assert result.baseline_test_rmse == expected


def test_relative_improvement(result):
    expected = 1.0 - result.selected_test_rmse / result.baseline_test_rmse

    assert result.relative_test_improvement == pytest.approx(expected)


def test_training_chronology(result):
    history = result.test_training_history

    assert (history["training_target_end"] < history["prediction_start"]).all()

    assert (history["training_end"] < history["training_target_end"]).all()


def test_training_fold_counts(result):
    assert result.test_training_history["prediction_count"].sum() == result.test_observation_count


def test_policy_is_frozen_during_testing(result):
    history = result.test_training_history

    assert (history["model"] == result.selection.model).all()

    assert (history["policy"] == result.selection.policy).all()


def test_summary_serializable(result):
    encoded = json.dumps(
        result.summary(),
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded["candidate_count"] == 18

    assert decoded["selected_model"] == (result.selection.model)


def test_test_shock_cannot_change_selection(
    prices,
    config,
    split,
    result,
):
    modified = prices.copy()

    modified.loc[split.test.start_date :] *= 2.0

    candidates = collect_validation_candidates(
        modified,
        config,
        retrain_interval=63,
        rolling_train_samples=200,
    )

    pd.testing.assert_frame_equal(
        candidates,
        result.validation_candidates,
        rtol=1e-12,
        atol=1e-12,
    )

    assert select_forecast_candidate(candidates) == (result.selection)


def test_zero_baseline_improvement_undefined(result):
    metrics = result.test_metrics.copy()

    metrics.loc[
        "validation_selected_baseline",
        "rmse",
    ] = 0.0

    modified = replace(
        result,
        test_metrics=metrics,
    )

    assert modified.relative_test_improvement is None


@pytest.mark.parametrize(
    "interval",
    [0, -1, True, 5001],
)
def test_invalid_retraining_interval(
    prices,
    config,
    interval,
):
    with pytest.raises(ValueError):
        run_volatility_experiment(
            prices,
            config,
            retrain_interval=interval,
        )


def test_insufficient_rolling_window(prices, config):
    with pytest.raises(ValueError):
        run_volatility_experiment(
            prices,
            config,
            rolling_train_samples=50,
        )
