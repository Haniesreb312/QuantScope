"""Objective validation-based volatility forecast selection."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)

MODEL_PRIORITY = (
    "historical_mean",
    "historical_volatility",
    "ewma",
    "ridge",
    "random_forest",
    "gradient_boosting",
)

POLICY_PRIORITY = (
    "fixed",
    "expanding",
    "rolling",
)


@dataclass(frozen=True, slots=True)
class ForecastSelection:
    """Selected forecasting model and validation evidence."""

    model: str
    policy: str
    validation_rmse: float
    candidate_count: int

    @property
    def is_machine_learning(self) -> bool:
        return self.model in (
            "ridge",
            "random_forest",
            "gradient_boosting",
        )


def rank_forecast_candidates(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """Rank validation candidates by RMSE and deterministic tie rules.

    The caller must supply validation results, never test-set results.
    Each model-policy pair must appear at most once.
    """
    if not isinstance(candidates, pd.DataFrame):
        raise ValueError("Candidates must be a pandas DataFrame.")

    if candidates.empty:
        raise ValueError("At least one forecast candidate is required.")

    if not candidates.columns.is_unique:
        raise ValueError("Candidate column names must be unique.")

    required = {"model", "policy", "rmse"}

    if not required.issubset(candidates.columns):
        raise ValueError("Missing required forecast candidate columns.")

    ranked = candidates.copy(deep=True)

    if not ranked["model"].isin(MODEL_PRIORITY).all():
        raise ValueError("Unsupported candidate model.")

    if not ranked["policy"].isin(POLICY_PRIORITY).all():
        raise ValueError("Unsupported candidate training policy.")

    if ranked.duplicated(["model", "policy"]).any():
        raise ValueError("Duplicate forecast model-policy candidates.")

    dtype = ranked["rmse"].dtype

    if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
        raise ValueError("Candidate RMSE must contain real numeric values.")

    values = ranked["rmse"].to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("Candidate RMSE must be finite and nonnegative.")

    ranked["rmse"] = values

    model_order = {name: position for position, name in enumerate(MODEL_PRIORITY)}

    policy_order = {name: position for position, name in enumerate(POLICY_PRIORITY)}

    model_rank = ranked["model"].map(model_order)
    policy_rank = ranked["policy"].map(policy_order)

    order = np.lexsort(
        (
            policy_rank.to_numpy(),
            model_rank.to_numpy(),
            ranked["rmse"].to_numpy(),
        )
    )

    return ranked.iloc[order].reset_index(drop=True)


def select_forecast_candidate(
    candidates: pd.DataFrame,
) -> ForecastSelection:
    """Choose one forecasting candidate using validation RMSE."""
    ranked = rank_forecast_candidates(candidates)

    winner = ranked.iloc[0]

    return ForecastSelection(
        model=str(winner["model"]),
        policy=str(winner["policy"]),
        validation_rmse=float(winner["rmse"]),
        candidate_count=len(ranked),
    )
