"""Tests for supervised financial volatility forecasting models."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.pipeline import Pipeline

from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.features import feature_names
from quantscope.ml.models import (
    MODEL_NAMES,
    TrainedVolatilityModel,
    create_regressor,
    fit_all_volatility_models,
    fit_volatility_model,
    predict_volatility_models,
)
from quantscope.ml.splitting import split_volatility_dataset


@pytest.fixture(scope="module")
def config():
    return MLConfig()


@pytest.fixture(scope="module")
def dataset(config):
    generator = np.random.default_rng(42)

    count = 899

    volatility = 0.012 + 0.008 * np.sin(np.arange(count) / 35.0)

    returns = generator.normal(
        loc=0.0003,
        scale=volatility,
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
        name="SPY",
    )

    return build_volatility_dataset(
        prices,
        config,
    )


@pytest.fixture(scope="module")
def split(dataset):
    return split_volatility_dataset(dataset)


@pytest.fixture(scope="module")
def models(split, config):
    return fit_all_volatility_models(
        split.train,
        config,
    )


class TestModelFactory:
    def test_supported_models(self):
        assert MODEL_NAMES == (
            "ridge",
            "random_forest",
            "gradient_boosting",
        )

    def test_ridge_pipeline(self):
        estimator = create_regressor("ridge")

        assert isinstance(estimator, Pipeline)

        assert list(estimator.named_steps) == [
            "scaler",
            "regressor",
        ]

        assert estimator.named_steps["regressor"].alpha == 10.0

    def test_random_forest(self):
        estimator = create_regressor("random_forest")

        assert isinstance(
            estimator,
            RandomForestRegressor,
        )

        assert estimator.n_estimators == 200
        assert estimator.max_depth == 6
        assert estimator.n_jobs == 1

    def test_gradient_boosting(self):
        estimator = create_regressor("gradient_boosting")

        assert isinstance(
            estimator,
            HistGradientBoostingRegressor,
        )

        assert estimator.early_stopping is False
        assert estimator.max_depth == 3

    @pytest.mark.parametrize(
        "name",
        ["random_forest", "gradient_boosting"],
    )
    def test_random_seed(self, name):
        estimator = create_regressor(
            name,
            MLConfig(random_seed=123),
        )

        assert estimator.random_state == 123

    @pytest.mark.parametrize(
        "name",
        ["", "lstm", "unknown", None, 42],
    )
    def test_invalid_model_name(self, name):
        with pytest.raises(ValueError):
            create_regressor(name)

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            create_regressor(
                "ridge",
                config={},
            )


class TestTraining:
    def test_all_models_fitted(self, models):
        assert tuple(models) == MODEL_NAMES

        assert all(
            isinstance(
                model,
                TrainedVolatilityModel,
            )
            for model in models.values()
        )

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_training_metadata(
        self,
        models,
        split,
        config,
        name,
    ):
        model = models[name]

        assert model.name == name
        assert model.config == config

        assert model.feature_columns == feature_names(config)

        assert model.training_start == split.train.start_date

        assert model.training_end == split.train.end_date

        assert model.training_target_end == split.train.final_target_date

        assert model.training_sample_count == split.train.sample_count

    def test_scaler_uses_only_training_data(
        self,
        models,
        split,
    ):
        scaler = models["ridge"].estimator.named_steps["scaler"]

        np.testing.assert_allclose(
            scaler.mean_,
            split.train.X.to_numpy().mean(axis=0),
        )

        assert scaler.n_samples_seen_ == (split.train.sample_count)

    def test_log_target_transformation(
        self,
        models,
        split,
    ):
        model = models["ridge"]

        X = split.validation.X

        raw = model.estimator.predict(X.to_numpy())

        expected = np.maximum(
            np.expm1(raw),
            0.0,
        )

        np.testing.assert_allclose(
            model.predict(X),
            expected,
        )

    def test_immutable_model_metadata(self, models):
        with pytest.raises(FrozenInstanceError):
            models["ridge"].name = "modified"

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_reproducibility(
        self,
        models,
        split,
        config,
        name,
    ):
        second = fit_volatility_model(
            name,
            split.train,
            config,
        )

        first_predictions = models[name].predict(split.validation.X)

        second_predictions = second.predict(split.validation.X)

        np.testing.assert_allclose(
            first_predictions,
            second_predictions,
            atol=1e-12,
            rtol=1e-12,
        )

    def test_inputs_not_modified(
        self,
        split,
        config,
    ):
        X = split.train.X.copy(deep=True)
        y = split.train.y.copy(deep=True)

        fit_volatility_model(
            "ridge",
            split.train,
            config,
        )

        pd.testing.assert_frame_equal(
            X,
            split.train.X,
        )

        pd.testing.assert_series_equal(
            y,
            split.train.y,
        )


class TestPrediction:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_validation_predictions(
        self,
        models,
        split,
        name,
    ):
        predictions = models[name].predict(split.validation.X)

        assert predictions.name == name

        assert predictions.index.equals(split.validation.X.index)

        assert len(predictions) == (split.validation.sample_count)

        assert np.isfinite(predictions).all()

        assert (predictions >= 0.0).all()

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_latest_prediction(
        self,
        models,
        dataset,
        name,
    ):
        result = models[name].predict(dataset.latest_features)

        assert len(result) == 1

        assert result.index[0] == dataset.historical_end

        assert np.isfinite(result.iloc[0])

        assert result.iloc[0] >= 0.0

    def test_combined_predictions(
        self,
        models,
        split,
    ):
        result = predict_volatility_models(
            models,
            split.validation.X,
        )

        assert tuple(result.columns) == MODEL_NAMES

        assert result.shape == (
            split.validation.sample_count,
            3,
        )

    def test_combined_predictions_reconcile(
        self,
        models,
        split,
    ):
        result = predict_volatility_models(
            models,
            split.validation.X,
        )

        for name, model in models.items():
            pd.testing.assert_series_equal(
                result[name],
                model.predict(split.validation.X),
            )

    def test_prediction_prefix_equivalence(
        self,
        models,
        split,
    ):
        model = models["ridge"]

        first = model.predict(split.validation.X)

        second = model.predict(split.validation.X.iloc[:10])

        np.testing.assert_allclose(
            first.iloc[:10],
            second,
            atol=1e-12,
        )


class TestChronologicalSafety:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_training_dates_rejected(
        self,
        models,
        split,
        name,
    ):
        with pytest.raises(
            ValueError,
            match="training target availability",
        ):
            models[name].predict(split.train.X)

    def test_target_availability_boundary_rejected(
        self,
        models,
        split,
    ):
        model = models["ridge"]

        X = split.validation.X.iloc[:1].copy()

        X.index = pd.DatetimeIndex([model.training_target_end])

        with pytest.raises(ValueError):
            model.predict(X)

    def test_future_date_accepted(
        self,
        models,
        split,
    ):
        model = models["ridge"]

        X = split.validation.X.iloc[:1].copy()

        X.index = pd.DatetimeIndex([model.training_target_end + pd.Timedelta(days=1)])

        result = model.predict(X)

        assert len(result) == 1


class TestValidation:
    @pytest.mark.parametrize(
        "value",
        [np.nan, np.inf, -np.inf],
    )
    def test_invalid_feature_values(
        self,
        models,
        split,
        value,
    ):
        X = split.validation.X.copy()

        X.iloc[0, 0] = value

        with pytest.raises(ValueError):
            models["ridge"].predict(X)

    @pytest.mark.parametrize(
        "dtype",
        ["str", "bool", "complex128"],
    )
    def test_invalid_feature_dtypes(
        self,
        models,
        split,
        dtype,
    ):
        X = split.validation.X.astype(dtype)

        with pytest.raises(ValueError):
            models["ridge"].predict(X)

    def test_missing_feature(self, models, split):
        X = split.validation.X.iloc[:, :-1]

        with pytest.raises(ValueError):
            models["ridge"].predict(X)

    def test_wrong_feature_order(
        self,
        models,
        split,
    ):
        X = split.validation.X.iloc[:, ::-1]

        with pytest.raises(ValueError):
            models["ridge"].predict(X)

    def test_empty_features(self, models, split):
        with pytest.raises(ValueError):
            models["ridge"].predict(split.validation.X.iloc[:0])

    def test_non_dataframe_features(
        self,
        models,
        split,
    ):
        with pytest.raises(ValueError):
            models["ridge"].predict(split.validation.X.to_numpy())

    def test_unsorted_prediction_dates(
        self,
        models,
        split,
    ):
        with pytest.raises(ValueError):
            models["ridge"].predict(split.validation.X.iloc[::-1])

    def test_invalid_prediction_index(
        self,
        models,
        split,
    ):
        with pytest.raises(ValueError):
            models["ridge"].predict(split.validation.X.reset_index(drop=True))

    def test_timezone_aware_prediction_dates(
        self,
        models,
        split,
    ):
        with pytest.raises(ValueError):
            models["ridge"].predict(split.validation.X.tz_localize("UTC"))

    def test_invalid_training_partition(self):
        with pytest.raises(ValueError):
            fit_volatility_model(
                "ridge",
                None,
            )

    def test_invalid_training_config(self, split):
        with pytest.raises(ValueError):
            fit_volatility_model(
                "ridge",
                split.train,
                config={},
            )

    def test_insufficient_training_samples(self, split):
        config = MLConfig(min_train_samples=1000)

        with pytest.raises(
            ValueError,
            match="Insufficient samples",
        ):
            fit_volatility_model(
                "ridge",
                split.train,
                config,
            )

    @pytest.mark.parametrize(
        "value",
        [-1.0, np.nan, np.inf],
    )
    def test_invalid_training_targets(
        self,
        split,
        value,
    ):
        targets = split.train.y.copy()

        targets.iloc[0] = value

        invalid = replace(
            split.train,
            y=targets,
        )

        with pytest.raises(ValueError):
            fit_volatility_model(
                "ridge",
                invalid,
            )

    def test_misaligned_training_targets(self, split):
        invalid = replace(
            split.train,
            y=split.train.y.iloc[:-1],
        )

        with pytest.raises(ValueError):
            fit_volatility_model(
                "ridge",
                invalid,
            )

    def test_misaligned_target_dates(self, split):
        invalid = replace(
            split.train,
            target_end_dates=(split.train.target_end_dates.iloc[:-1]),
        )

        with pytest.raises(ValueError):
            fit_volatility_model(
                "ridge",
                invalid,
            )

    def test_invalid_target_availability(self, split):
        dates = split.train.target_end_dates.copy()

        dates.iloc[0] = split.train.X.index[0]

        invalid = replace(
            split.train,
            target_end_dates=dates,
        )

        with pytest.raises(ValueError):
            fit_volatility_model(
                "ridge",
                invalid,
            )

    def test_empty_model_collection(self, split):
        with pytest.raises(ValueError):
            predict_volatility_models(
                {},
                split.validation.X,
            )

    def test_invalid_model_collection(self, split):
        with pytest.raises(ValueError):
            predict_volatility_models(
                {"ridge": None},
                split.validation.X,
            )

    def test_mismatched_model_name(
        self,
        models,
        split,
    ):
        with pytest.raises(ValueError):
            predict_volatility_models(
                {"incorrect": models["ridge"]},
                split.validation.X,
            )


class ConstantEstimator:
    """Controlled estimator for inverse-transform edge-case tests."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(
            len(X),
            self.value,
            dtype=np.float64,
        )


def test_negative_transformed_prediction_clipped(
    models,
    split,
):
    model = replace(
        models["ridge"],
        estimator=ConstantEstimator(-0.2),
    )

    result = model.predict(split.validation.X)

    assert (result == 0.0).all()


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, 1000.0],
)
def test_invalid_transformed_predictions(
    models,
    split,
    value,
):
    model = replace(
        models["ridge"],
        estimator=ConstantEstimator(value),
    )

    with pytest.raises(ValueError):
        model.predict(split.validation.X)
