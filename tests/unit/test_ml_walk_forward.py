"""Tests for chronological walk-forward volatility forecasting."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.baselines import BASELINE_NAMES
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.metrics import compare_volatility_forecasts
from quantscope.ml.models import MODEL_NAMES
from quantscope.ml.splitting import split_volatility_dataset
from quantscope.ml.walk_forward import (
    WalkForwardConfig,
    evaluate_walk_forward,
)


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
def ml_config():
    return MLConfig(
        forecast_horizon=5,
        feature_windows=(5, 10, 21),
        min_train_samples=100,
        min_evaluation_samples=20,
    )


@pytest.fixture(scope="module")
def dataset(prices, ml_config):
    return build_volatility_dataset(prices, ml_config)


@pytest.fixture(scope="module")
def expanding(prices, ml_config):
    return evaluate_walk_forward(
        prices,
        ml_config,
        WalkForwardConfig(
            retrain_interval=21,
            model_names=("ridge",),
        ),
    )


@pytest.fixture(scope="module")
def rolling(prices, ml_config):
    return evaluate_walk_forward(
        prices,
        ml_config,
        WalkForwardConfig(
            window_type="rolling",
            retrain_interval=21,
            rolling_train_samples=200,
            model_names=("ridge",),
        ),
    )


def test_default_configuration():
    config = WalkForwardConfig()

    assert config.window_type == "expanding"
    assert config.retrain_interval == 21
    assert config.rolling_train_samples == 504
    assert config.model_names == MODEL_NAMES


def test_frozen_configuration():
    config = WalkForwardConfig()

    with pytest.raises(FrozenInstanceError):
        config.retrain_interval = 5


@pytest.mark.parametrize(
    "field, value",
    [
        ("window_type", "unknown"),
        ("window_type", None),
        ("retrain_interval", 0),
        ("retrain_interval", -1),
        ("retrain_interval", True),
        ("retrain_interval", 1.5),
        ("retrain_interval", 5001),
        ("rolling_train_samples", 0),
        ("rolling_train_samples", False),
        ("rolling_train_samples", 50_001),
        ("model_names", ["ridge"]),
        ("model_names", ("unknown",)),
        ("model_names", ("ridge", "ridge")),
        ("model_names", (None,)),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        WalkForwardConfig(**{field: value})


def test_numpy_integer_configuration():
    config = WalkForwardConfig(
        retrain_interval=np.int64(21),
        rolling_train_samples=np.int64(200),
    )

    assert type(config.retrain_interval) is int
    assert type(config.rolling_train_samples) is int


def test_forecast_columns(expanding):
    assert tuple(expanding.forecasts.columns) == (BASELINE_NAMES + ("ridge",))


def test_validation_dates_preserved(expanding, dataset):
    split = split_volatility_dataset(dataset)

    assert expanding.forecasts.index.equals(split.validation.X.index)

    pd.testing.assert_series_equal(
        expanding.actual,
        split.validation.y,
    )


def test_test_dates_excluded(expanding, dataset):
    split = split_volatility_dataset(dataset)

    assert expanding.forecasts.index.intersection(split.test.X.index).empty

    assert expanding.evaluation_end < split.test.start_date


def test_forecasts_are_finite(expanding):
    values = expanding.forecasts.to_numpy()

    assert np.isfinite(values).all()
    assert (values >= 0.0).all()


def test_fold_count(expanding):
    expected = (expanding.observation_count + 20) // 21

    assert expanding.fold_count == expected


def test_fold_observation_accounting(expanding):
    assert sum(fold.prediction_count for fold in expanding.folds) == expanding.observation_count


def test_sequential_fold_numbers(expanding):
    assert [fold.fold_number for fold in expanding.folds] == list(
        range(1, expanding.fold_count + 1)
    )


def test_fold_boundaries(expanding):
    for fold in expanding.folds:
        assert fold.training_start <= fold.training_end

        assert fold.training_end < fold.training_target_end < fold.prediction_start

        assert fold.prediction_start <= fold.prediction_end


def test_no_overlapping_forecast_blocks(expanding):
    for first, second in zip(
        expanding.folds[:-1],
        expanding.folds[1:],
        strict=True,
    ):
        assert first.prediction_end < second.prediction_start


def test_expanding_training_sizes(expanding):
    counts = [fold.training_sample_count for fold in expanding.folds]

    assert counts == sorted(counts)
    assert counts[-1] > counts[0]


def test_expanding_training_start(expanding):
    starts = {fold.training_start for fold in expanding.folds}

    assert len(starts) == 1


def test_rolling_training_sizes(rolling):
    assert all(fold.training_sample_count == 200 for fold in rolling.folds)


def test_rolling_training_start_moves(rolling):
    starts = [fold.training_start for fold in rolling.folds]

    assert starts == sorted(starts)
    assert starts[-1] > starts[0]


@pytest.mark.parametrize("kind", ["expanding", "rolling"])
def test_exact_training_availability(
    kind,
    expanding,
    rolling,
    dataset,
):
    result = expanding if kind == "expanding" else rolling

    for fold in result.folds:
        eligible = dataset.target_end_dates[dataset.target_end_dates < fold.prediction_start]

        if kind == "rolling":
            eligible = eligible.iloc[-200:]

        assert fold.training_sample_count == len(eligible)

        assert fold.training_start == eligible.index[0]
        assert fold.training_end == eligible.index[-1]
        assert fold.training_target_end == eligible.max()


def test_initial_fold_reconciles_with_holdout(
    expanding,
    dataset,
):
    split = split_volatility_dataset(dataset)

    first = expanding.folds[0]

    assert first.training_sample_count == split.train.sample_count
    assert first.training_end == split.train.end_date


def test_historical_mean_refitted(expanding, dataset):
    for fold in expanding.folds:
        eligible = dataset.y.loc[fold.training_start : fold.training_end]

        predictions = expanding.forecasts.loc[
            fold.prediction_start : fold.prediction_end,
            "historical_mean",
        ]

        np.testing.assert_allclose(
            predictions,
            eligible.mean(),
        )


def test_metrics_reconcile(expanding):
    expected = compare_volatility_forecasts(
        expanding.actual,
        expanding.forecasts,
    )

    pd.testing.assert_frame_equal(
        expanding.metrics,
        expected,
    )


def test_best_model(expanding):
    assert expanding.best_model == expanding.metrics.index[0]

    assert expanding.metrics["rmse"].is_monotonic_increasing


def test_folds_frame(expanding):
    frame = expanding.folds_frame()

    assert len(frame) == expanding.fold_count
    assert frame.index.name == "fold"

    assert frame["prediction_count"].sum() == expanding.observation_count


def test_baseline_only_evaluation(prices, ml_config):
    result = evaluate_walk_forward(
        prices,
        ml_config,
        WalkForwardConfig(
            retrain_interval=21,
            model_names=(),
        ),
    )

    assert tuple(result.forecasts.columns) == BASELINE_NAMES


def test_single_fold_evaluation(prices, ml_config):
    result = evaluate_walk_forward(
        prices,
        ml_config,
        WalkForwardConfig(
            retrain_interval=5000,
            model_names=(),
        ),
    )

    assert result.fold_count == 1


def test_all_supported_models(prices, ml_config):
    result = evaluate_walk_forward(
        prices,
        ml_config,
        WalkForwardConfig(retrain_interval=5000),
    )

    assert tuple(result.forecasts.columns) == (BASELINE_NAMES + MODEL_NAMES)

    assert len(result.metrics) == 6


def test_repeatable_ridge_predictions(
    prices,
    ml_config,
    expanding,
):
    second = evaluate_walk_forward(
        prices,
        ml_config,
        expanding.config,
    )

    pd.testing.assert_frame_equal(
        expanding.forecasts,
        second.forecasts,
        rtol=1e-12,
        atol=1e-12,
    )


def test_future_price_shock_does_not_change_previous_folds(
    prices,
    ml_config,
    expanding,
):
    cutoff = expanding.folds[1].prediction_start

    changed = prices.copy()
    changed.loc[cutoff:] *= 2.0

    result = evaluate_walk_forward(
        changed,
        ml_config,
        expanding.config,
    )

    before = expanding.forecasts.index < cutoff

    pd.testing.assert_frame_equal(
        expanding.forecasts.loc[before],
        result.forecasts.loc[before],
        rtol=1e-12,
        atol=1e-12,
    )


def test_test_period_shock_does_not_change_validation_forecasts(
    prices,
    ml_config,
    dataset,
    expanding,
):
    split = split_volatility_dataset(dataset)

    changed = prices.copy()

    changed.loc[split.test.start_date :] *= 3.0

    result = evaluate_walk_forward(
        changed,
        ml_config,
        expanding.config,
    )

    pd.testing.assert_frame_equal(
        expanding.forecasts,
        result.forecasts,
        rtol=1e-12,
        atol=1e-12,
    )

    pd.testing.assert_series_equal(
        expanding.actual,
        result.actual,
    )


def test_invalid_walk_forward_config(prices, ml_config):
    with pytest.raises(ValueError):
        evaluate_walk_forward(
            prices,
            ml_config,
            config={},
        )


def test_invalid_ml_config(prices):
    with pytest.raises(ValueError):
        evaluate_walk_forward(
            prices,
            ml_config={},
        )


def test_insufficient_rolling_window(prices, ml_config):
    with pytest.raises(
        ValueError,
        match="smaller than minimum",
    ):
        evaluate_walk_forward(
            prices,
            ml_config,
            WalkForwardConfig(
                window_type="rolling",
                rolling_train_samples=50,
            ),
        )


def test_excessive_fold_count(prices, ml_config):
    with pytest.raises(
        ValueError,
        match="fold limit",
    ):
        evaluate_walk_forward(
            prices,
            ml_config,
            WalkForwardConfig(
                retrain_interval=1,
                model_names=(),
            ),
        )


def test_inputs_are_not_modified(prices, ml_config):
    original = prices.copy(deep=True)

    evaluate_walk_forward(
        prices,
        ml_config,
        WalkForwardConfig(
            retrain_interval=5000,
            model_names=(),
        ),
    )

    pd.testing.assert_series_equal(prices, original)


def test_constant_price_forecasts(prices, ml_config):
    constant = prices * 0.0 + 100.0

    result = evaluate_walk_forward(
        constant,
        ml_config,
        WalkForwardConfig(
            retrain_interval=5000,
            model_names=("ridge",),
        ),
    )

    assert (result.forecasts.to_numpy() == 0.0).all()

    assert (result.metrics["rmse"] == 0.0).all()


def test_custom_retraining_interval(
    prices,
    ml_config,
    expanding,
):
    config = replace(
        expanding.config,
        retrain_interval=30,
        model_names=(),
    )

    result = evaluate_walk_forward(
        prices,
        ml_config,
        config,
    )

    assert all(fold.prediction_count == 30 for fold in result.folds[:-1])

    assert 1 <= result.folds[-1].prediction_count <= 30
