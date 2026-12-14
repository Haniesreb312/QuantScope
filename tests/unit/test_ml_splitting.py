"""Tests for chronological splitting and forward-target purging."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.splitting import split_volatility_dataset


@pytest.fixture
def prices():
    generator = np.random.default_rng(42)

    returns = generator.normal(
        0.0005,
        0.015,
        size=1257,
    )

    values = np.concatenate(
        [
            [100.0],
            100.0 * np.exp(np.cumsum(returns)),
        ]
    )

    return pd.Series(
        values,
        index=pd.bdate_range(
            "2020-01-02",
            periods=1258,
        ),
        name="SPY",
    )


@pytest.fixture
def dataset(prices):
    return build_volatility_dataset(prices)


def test_default_partition_counts(dataset):
    result = split_volatility_dataset(dataset)

    assert result.train.sample_count == 683
    assert result.validation.sample_count == 213
    assert result.test.sample_count == 236

    assert result.purged_count == 42
    assert result.retained_count == 1132
    assert result.original_count == 1174


def test_partition_chronology(dataset):
    result = split_volatility_dataset(dataset)

    assert result.train.end_date < result.validation.start_date

    assert result.validation.end_date < result.test.start_date


def test_training_target_leakage_prevention(dataset):
    result = split_volatility_dataset(dataset)

    assert (result.train.target_end_dates < result.validation.start_date).all()


def test_validation_target_leakage_prevention(dataset):
    result = split_volatility_dataset(dataset)

    assert (result.validation.target_end_dates < result.test.start_date).all()


def test_no_overlapping_partitions(dataset):
    result = split_volatility_dataset(dataset)

    train = result.train.X.index
    validation = result.validation.X.index
    test = result.test.X.index

    assert train.intersection(validation).empty
    assert train.intersection(test).empty
    assert validation.intersection(test).empty


def test_exact_purged_training_dates(dataset):
    result = split_volatility_dataset(dataset)

    expected = tuple(dataset.X.index[683:704])

    assert result.purged_train_dates == expected


def test_exact_purged_validation_dates(dataset):
    result = split_volatility_dataset(dataset)

    expected = tuple(dataset.X.index[917:938])

    assert result.purged_validation_dates == expected


def test_complete_sample_accounting(dataset):
    result = split_volatility_dataset(dataset)

    dates = (
        set(result.train.X.index)
        | set(result.validation.X.index)
        | set(result.test.X.index)
        | set(result.purged_train_dates)
        | set(result.purged_validation_dates)
    )

    assert dates == set(dataset.X.index)


def test_test_partition_is_preserved(dataset):
    result = split_volatility_dataset(dataset)

    pd.testing.assert_frame_equal(
        result.test.X,
        dataset.X.iloc[938:],
    )


@pytest.mark.parametrize("horizon", [1, 5, 10, 21, 63])
def test_purge_matches_forecast_horizon(prices, horizon):
    config = MLConfig(forecast_horizon=horizon)

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    result = split_volatility_dataset(dataset)

    assert len(result.purged_train_dates) == horizon

    assert len(result.purged_validation_dates) == horizon

    assert result.purged_count == 2 * horizon


def test_custom_split_fractions(prices):
    config = MLConfig(
        train_fraction=0.70,
        validation_fraction=0.15,
    )

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    result = split_volatility_dataset(dataset)

    assert result.train.sample_count == 800
    assert result.validation.sample_count == 155
    assert result.test.sample_count == 177


def test_partition_feature_alignment(dataset):
    result = split_volatility_dataset(dataset)

    for partition in (
        result.train,
        result.validation,
        result.test,
    ):
        assert partition.X.index.equals(partition.y.index)

        assert partition.X.index.equals(partition.target_end_dates.index)

        assert partition.X.shape[1] == 20


def test_partition_values_preserved(dataset):
    result = split_volatility_dataset(dataset)

    for partition in (
        result.train,
        result.validation,
        result.test,
    ):
        pd.testing.assert_frame_equal(
            partition.X,
            dataset.X.loc[partition.X.index],
        )

        pd.testing.assert_series_equal(
            partition.y,
            dataset.y.loc[partition.y.index],
        )


def test_partition_mutation_isolated(dataset):
    original = dataset.X.copy(deep=True)

    result = split_volatility_dataset(dataset)

    result.train.X.iloc[0, 0] = 999.0

    pd.testing.assert_frame_equal(
        dataset.X,
        original,
    )


def test_latest_unlabeled_rows_are_excluded(dataset):
    result = split_volatility_dataset(dataset)

    assert result.test.X.index.intersection(dataset.inference_features.index).empty


def test_irregular_calendar(prices):
    irregular = prices.drop(prices.index[100:120])

    dataset = build_volatility_dataset(irregular)

    result = split_volatility_dataset(dataset)

    assert result.purged_count == 42

    assert result.train.final_target_date < result.validation.start_date


def test_insufficient_training_samples(prices):
    config = MLConfig(min_train_samples=1000)

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient training",
    ):
        split_volatility_dataset(dataset)


def test_insufficient_validation_samples(prices):
    config = MLConfig(
        min_evaluation_samples=230,
    )

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient validation",
    ):
        split_volatility_dataset(dataset)


def test_insufficient_test_samples(prices):
    config = MLConfig(
        train_fraction=0.60,
        validation_fraction=0.35,
        min_evaluation_samples=100,
    )

    dataset = build_volatility_dataset(
        prices,
        config,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient independent test",
    ):
        split_volatility_dataset(dataset)


def test_empty_partition_rejected(prices):
    dataset = build_volatility_dataset(prices.iloc[:85])

    with pytest.raises(ValueError):
        split_volatility_dataset(dataset)


@pytest.mark.parametrize("value", [None, {}, [], "dataset"])
def test_invalid_dataset(value):
    with pytest.raises(ValueError):
        split_volatility_dataset(value)


def test_misaligned_targets(dataset):
    invalid = replace(
        dataset,
        y=dataset.y.iloc[:-1],
    )

    with pytest.raises(ValueError):
        split_volatility_dataset(invalid)


def test_misaligned_target_end_dates(dataset):
    invalid = replace(
        dataset,
        target_end_dates=dataset.target_end_dates.iloc[:-1],
    )

    with pytest.raises(ValueError):
        split_volatility_dataset(invalid)


def test_invalid_target_chronology(dataset):
    dates = dataset.target_end_dates.copy()

    dates.iloc[0] = dataset.X.index[0]

    invalid = replace(
        dataset,
        target_end_dates=dates,
    )

    with pytest.raises(ValueError):
        split_volatility_dataset(invalid)


def test_missing_target_end_date(dataset):
    dates = dataset.target_end_dates.copy()

    dates.iloc[0] = pd.NaT

    invalid = replace(
        dataset,
        target_end_dates=dates,
    )

    with pytest.raises(ValueError):
        split_volatility_dataset(invalid)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_features(dataset, value):
    X = dataset.X.copy()

    X.iloc[0, 0] = value

    invalid = replace(dataset, X=X)

    with pytest.raises(ValueError):
        split_volatility_dataset(invalid)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_invalid_target_values(dataset, value):
    y = dataset.y.copy()

    y.iloc[0] = value

    invalid = replace(dataset, y=y)

    with pytest.raises(ValueError):
        split_volatility_dataset(invalid)
