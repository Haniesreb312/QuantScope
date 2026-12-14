"""Tests for financial model interpretability."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.interpretability import (
    calculate_native_importance,
    calculate_permutation_importance,
)
from quantscope.ml.metrics import evaluate_volatility_forecast
from quantscope.ml.models import (
    MODEL_NAMES,
    fit_all_volatility_models,
)
from quantscope.ml.splitting import split_volatility_dataset


@pytest.fixture(scope="module")
def config():
    return MLConfig(
        forecast_horizon=5,
        feature_windows=(5, 10, 21),
        min_train_samples=100,
        min_evaluation_samples=20,
    )


@pytest.fixture(scope="module")
def split(config):
    generator = np.random.default_rng(42)

    count = 599

    returns = generator.normal(
        loc=0.0003,
        scale=0.015 + 0.008 * np.sin(np.arange(count) / 30.0),
    )

    prices = pd.Series(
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
    )

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    return split_volatility_dataset(dataset)


@pytest.fixture(scope="module")
def models(split, config):
    return fit_all_volatility_models(
        split.train,
        config,
    )


class TestNativeImportance:
    @pytest.mark.parametrize(
        "name",
        ["ridge", "random_forest"],
    )
    def test_feature_accounting(self, models, name):
        model = models[name]

        result = calculate_native_importance(model)

        assert len(result) == len(model.feature_columns)

        assert set(result["feature"]) == set(model.feature_columns)

        assert result["feature"].is_unique

    @pytest.mark.parametrize(
        "name",
        ["ridge", "random_forest"],
    )
    def test_sorted_importance(self, models, name):
        result = calculate_native_importance(models[name])

        assert result["absolute_importance"].is_monotonic_decreasing

    def test_ridge_coefficients(self, models):
        model = models["ridge"]

        result = calculate_native_importance(model)

        ordered = result.set_index("feature").loc[list(model.feature_columns)]

        coefficients = model.estimator.named_steps["regressor"].coef_

        np.testing.assert_allclose(
            ordered["value"],
            coefficients,
        )

        np.testing.assert_allclose(
            ordered["absolute_importance"],
            np.abs(coefficients),
        )

        assert (ordered["method"] == "standardized_coefficient").all()

    def test_random_forest_importance(self, models):
        model = models["random_forest"]

        result = calculate_native_importance(model)

        ordered = result.set_index("feature").loc[list(model.feature_columns)]

        np.testing.assert_allclose(
            ordered["value"],
            model.estimator.feature_importances_,
        )

        assert (ordered["value"] >= 0.0).all()

        assert ordered["value"].sum() == pytest.approx(1.0)

    def test_gradient_boosting_native_unsupported(
        self,
        models,
    ):
        with pytest.raises(ValueError):
            calculate_native_importance(models["gradient_boosting"])

    def test_invalid_model(self):
        with pytest.raises(ValueError):
            calculate_native_importance(None)

    def test_wrong_feature_count(self, models):
        model = replace(
            models["ridge"],
            feature_columns=("invalid",),
        )

        with pytest.raises(ValueError):
            calculate_native_importance(model)


class TestPermutationImportance:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_supported_models(self, models, split, name):
        model = models[name]

        result = calculate_permutation_importance(
            model,
            split.validation.X.iloc[:20],
            split.validation.y.iloc[:20],
            repeats=2,
        )

        assert len(result) == len(model.feature_columns)

        assert set(result["feature"]) == set(model.feature_columns)

        assert np.isfinite(
            result[
                [
                    "importance_mean",
                    "importance_std",
                    "original_rmse",
                ]
            ].to_numpy()
        ).all()

        assert (result["importance_std"] >= 0.0).all()

        assert result["importance_mean"].is_monotonic_decreasing

        assert (result["repeats"] == 2).all()

    def test_original_rmse_reconciles(self, models, split):
        model = models["ridge"]

        X = split.validation.X.iloc[:20]
        y = split.validation.y.iloc[:20]

        expected = evaluate_volatility_forecast(
            y,
            model.predict(X),
        ).rmse

        result = calculate_permutation_importance(
            model,
            X,
            y,
            repeats=2,
        )

        np.testing.assert_allclose(
            result["original_rmse"],
            expected,
        )

    def test_reproducibility(self, models, split):
        model = models["ridge"]

        X = split.validation.X.iloc[:20]
        y = split.validation.y.iloc[:20]

        first = calculate_permutation_importance(
            model,
            X,
            y,
            repeats=2,
            random_seed=123,
        )

        second = calculate_permutation_importance(
            model,
            X,
            y,
            repeats=2,
            random_seed=123,
        )

        pd.testing.assert_frame_equal(
            first,
            second,
        )

    def test_single_repeat_zero_dispersion(
        self,
        models,
        split,
    ):
        result = calculate_permutation_importance(
            models["ridge"],
            split.validation.X.iloc[:20],
            split.validation.y.iloc[:20],
            repeats=1,
        )

        assert (result["importance_std"] == 0.0).all()

    def test_constant_features_zero_importance(
        self,
        models,
        split,
    ):
        X = split.validation.X.iloc[:20].copy()

        for column in X.columns:
            X[column] = X[column].iloc[0]

        result = calculate_permutation_importance(
            models["ridge"],
            X,
            split.validation.y.iloc[:20],
            repeats=2,
        )

        np.testing.assert_allclose(
            result["importance_mean"],
            0.0,
            atol=1e-12,
        )

    def test_inputs_not_modified(self, models, split):
        X = split.validation.X.iloc[:20].copy()
        y = split.validation.y.iloc[:20].copy()

        original_X = X.copy(deep=True)
        original_y = y.copy(deep=True)

        calculate_permutation_importance(
            models["ridge"],
            X,
            y,
            repeats=2,
        )

        pd.testing.assert_frame_equal(X, original_X)
        pd.testing.assert_series_equal(y, original_y)

    def test_estimator_not_modified(self, models, split):
        model = models["ridge"]

        X = split.validation.X.iloc[:20]
        y = split.validation.y.iloc[:20]

        original = model.predict(X)

        calculate_permutation_importance(
            model,
            X,
            y,
            repeats=2,
        )

        pd.testing.assert_series_equal(
            original,
            model.predict(X),
        )

    def test_training_dates_rejected(self, models, split):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                models["ridge"],
                split.train.X,
                split.train.y,
                repeats=1,
            )

    def test_misaligned_targets_rejected(self, models, split):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                models["ridge"],
                split.validation.X.iloc[:20],
                split.validation.y.iloc[1:21],
                repeats=1,
            )

    @pytest.mark.parametrize(
        "repeats",
        [0, -1, True, 1.5, 51, None],
    )
    def test_invalid_repeat_count(
        self,
        models,
        split,
        repeats,
    ):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                models["ridge"],
                split.validation.X,
                split.validation.y,
                repeats=repeats,
            )

    @pytest.mark.parametrize(
        "seed",
        [-1, True, 1.5, 2**32, "42"],
    )
    def test_invalid_random_seed(
        self,
        models,
        split,
        seed,
    ):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                models["ridge"],
                split.validation.X,
                split.validation.y,
                random_seed=seed,
            )

    def test_insufficient_observations(self, models, split):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                models["ridge"],
                split.validation.X.iloc[:1],
                split.validation.y.iloc[:1],
            )

    def test_invalid_model(self, split):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                None,
                split.validation.X,
                split.validation.y,
            )

    def test_invalid_features(self, models, split):
        with pytest.raises(ValueError):
            calculate_permutation_importance(
                models["ridge"],
                None,
                split.validation.y,
            )

    def test_workload_limit(
        self,
        models,
        split,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "quantscope.ml.interpretability.MAX_PERMUTATION_PREDICTIONS",
            10,
        )

        with pytest.raises(
            ValueError,
            match="workload limit",
        ):
            calculate_permutation_importance(
                models["ridge"],
                split.validation.X,
                split.validation.y,
            )
