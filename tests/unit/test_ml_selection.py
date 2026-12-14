"""Tests for objective validation-based forecast selection."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.selection import (
    ForecastSelection,
    rank_forecast_candidates,
    select_forecast_candidate,
)


@pytest.fixture
def candidates():
    return pd.DataFrame(
        {
            "model": [
                "ridge",
                "ewma",
                "random_forest",
                "gradient_boosting",
                "historical_mean",
            ],
            "policy": [
                "fixed",
                "fixed",
                "expanding",
                "rolling",
                "fixed",
            ],
            "rmse": [0.04, 0.03, 0.05, 0.035, 0.06],
        }
    )


def test_lowest_rmse_selected(candidates):
    result = select_forecast_candidate(candidates)

    assert result.model == "ewma"
    assert result.policy == "fixed"
    assert result.validation_rmse == pytest.approx(0.03)
    assert result.candidate_count == 5


def test_machine_learning_not_automatically_preferred(candidates):
    result = select_forecast_candidate(candidates)

    assert result.is_machine_learning is False


def test_machine_learning_candidate_can_win(candidates):
    modified = candidates.copy()

    modified.loc[
        modified["model"] == "ridge",
        "rmse",
    ] = 0.01

    result = select_forecast_candidate(modified)

    assert result.model == "ridge"
    assert result.is_machine_learning is True


def test_ranked_rmse_order(candidates):
    result = rank_forecast_candidates(candidates)

    assert result["rmse"].is_monotonic_increasing


def test_model_tie_prefers_simpler_method():
    frame = pd.DataFrame(
        {
            "model": [
                "gradient_boosting",
                "ridge",
                "ewma",
                "historical_mean",
            ],
            "policy": ["fixed"] * 4,
            "rmse": [0.05] * 4,
        }
    )

    ranked = rank_forecast_candidates(frame)

    assert list(ranked["model"]) == [
        "historical_mean",
        "ewma",
        "ridge",
        "gradient_boosting",
    ]


def test_policy_tie_prefers_fixed():
    frame = pd.DataFrame(
        {
            "model": ["ridge"] * 3,
            "policy": ["rolling", "expanding", "fixed"],
            "rmse": [0.05] * 3,
        }
    )

    result = rank_forecast_candidates(frame)

    assert list(result["policy"]) == [
        "fixed",
        "expanding",
        "rolling",
    ]


def test_exact_zero_rmse(candidates):
    candidates.loc[0, "rmse"] = 0.0

    result = select_forecast_candidate(candidates)

    assert result.validation_rmse == 0.0


def test_input_order_does_not_change_selection(candidates):
    first = select_forecast_candidate(candidates)

    second = select_forecast_candidate(candidates.iloc[::-1])

    assert first == second


def test_input_is_not_modified(candidates):
    original = candidates.copy(deep=True)

    rank_forecast_candidates(candidates)

    pd.testing.assert_frame_equal(candidates, original)


def test_frozen_selection(candidates):
    result = select_forecast_candidate(candidates)

    with pytest.raises(FrozenInstanceError):
        result.model = "ridge"


@pytest.mark.parametrize(
    "model",
    ["ridge", "random_forest", "gradient_boosting"],
)
def test_ml_model_classification(model):
    result = ForecastSelection(
        model=model,
        policy="fixed",
        validation_rmse=0.1,
        candidate_count=1,
    )

    assert result.is_machine_learning


@pytest.mark.parametrize(
    "model",
    ["historical_mean", "historical_volatility", "ewma"],
)
def test_baseline_classification(model):
    result = ForecastSelection(
        model=model,
        policy="fixed",
        validation_rmse=0.1,
        candidate_count=1,
    )

    assert not result.is_machine_learning


@pytest.mark.parametrize(
    "value",
    [-1.0, np.nan, np.inf, -np.inf],
)
def test_invalid_rmse(candidates, value):
    candidates.loc[0, "rmse"] = value

    with pytest.raises(ValueError):
        select_forecast_candidate(candidates)


@pytest.mark.parametrize(
    "dtype",
    ["str", "bool", "complex128"],
)
def test_invalid_rmse_dtype(candidates, dtype):
    candidates["rmse"] = candidates["rmse"].astype(dtype)

    with pytest.raises(ValueError):
        select_forecast_candidate(candidates)


@pytest.mark.parametrize(
    "column",
    ["model", "policy", "rmse"],
)
def test_missing_column(candidates, column):
    with pytest.raises(ValueError):
        select_forecast_candidate(candidates.drop(columns=column))


def test_duplicate_candidates(candidates):
    duplicated = pd.concat(
        [candidates, candidates.iloc[:1]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        select_forecast_candidate(duplicated)


def test_unknown_model(candidates):
    candidates.loc[0, "model"] = "unknown"

    with pytest.raises(ValueError):
        select_forecast_candidate(candidates)


def test_unknown_policy(candidates):
    candidates.loc[0, "policy"] = "unknown"

    with pytest.raises(ValueError):
        select_forecast_candidate(candidates)


def test_empty_candidates(candidates):
    with pytest.raises(ValueError):
        select_forecast_candidate(candidates.iloc[:0])


@pytest.mark.parametrize("value", [None, {}, []])
def test_invalid_candidate_collection(value):
    with pytest.raises(ValueError):
        select_forecast_candidate(value)


def test_duplicate_columns(candidates):
    frame = pd.concat(
        [candidates, candidates[["rmse"]]],
        axis=1,
    )

    with pytest.raises(ValueError):
        select_forecast_candidate(frame)


def test_additional_metrics_preserved(candidates):
    candidates["qlike"] = 0.1

    ranked = rank_forecast_candidates(candidates)

    assert "qlike" in ranked.columns
    assert (ranked["qlike"] == 0.1).all()


def test_single_candidate(candidates):
    result = select_forecast_candidate(candidates.iloc[:1])

    assert result.model == "ridge"
    assert result.candidate_count == 1
