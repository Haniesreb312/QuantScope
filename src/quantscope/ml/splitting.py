"""Chronological dataset splitting with forward-label leakage prevention."""

from dataclasses import dataclass
from math import floor

import numpy as np
import pandas as pd

from quantscope.ml.dataset import VolatilityDataset


@dataclass(frozen=True, slots=True)
class DatasetPartition:
    """A chronological supervised learning partition."""

    X: pd.DataFrame
    y: pd.Series
    target_end_dates: pd.Series

    @property
    def sample_count(self) -> int:
        return len(self.X)

    @property
    def start_date(self) -> pd.Timestamp:
        return self.X.index[0]

    @property
    def end_date(self) -> pd.Timestamp:
        return self.X.index[-1]

    @property
    def final_target_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.target_end_dates.max())


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Training, validation, and testing partitions."""

    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition
    purged_train_dates: tuple[pd.Timestamp, ...]
    purged_validation_dates: tuple[pd.Timestamp, ...]

    @property
    def purged_count(self) -> int:
        return len(self.purged_train_dates) + len(self.purged_validation_dates)

    @property
    def retained_count(self) -> int:
        return self.train.sample_count + self.validation.sample_count + self.test.sample_count

    @property
    def original_count(self) -> int:
        return self.retained_count + self.purged_count


def _validate_dataset(dataset: VolatilityDataset) -> None:
    """Validate chronological alignment before splitting."""
    if not isinstance(dataset, VolatilityDataset):
        raise ValueError("Dataset must be a VolatilityDataset instance.")

    index = dataset.X.index

    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Dataset requires a DatetimeIndex.")

    if (
        index.empty
        or index.hasnans
        or index.tz is not None
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("Invalid supervised dataset chronology.")

    if not index.equals(dataset.y.index):
        raise ValueError("Feature and target dates must match.")

    if not index.equals(dataset.target_end_dates.index):
        raise ValueError("Target availability dates must align.")

    target_dates = pd.DatetimeIndex(dataset.target_end_dates)

    if (
        target_dates.hasnans
        or target_dates.tz is not None
        or not target_dates.is_unique
        or not target_dates.is_monotonic_increasing
        or not (target_dates > index).all()
        or target_dates[-1] > dataset.historical_end
    ):
        raise ValueError("Invalid target availability dates.")

    if not np.isfinite(dataset.X.to_numpy()).all():
        raise ValueError("Features must be finite.")

    if not np.isfinite(dataset.y.to_numpy()).all():
        raise ValueError("Targets must be finite.")

    if (dataset.y < 0.0).any():
        raise ValueError("Volatility targets cannot be negative.")


def _make_partition(
    dataset: VolatilityDataset,
    dates: pd.DatetimeIndex,
) -> DatasetPartition:
    """Create an independent chronological partition."""
    return DatasetPartition(
        X=dataset.X.loc[dates].copy(),
        y=dataset.y.loc[dates].copy(),
        target_end_dates=dataset.target_end_dates.loc[dates].copy(),
    )


def _purge_partition(
    dataset: VolatilityDataset,
    dates: pd.DatetimeIndex,
    boundary: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, tuple[pd.Timestamp, ...]]:
    """Remove observations with labels reaching the next partition."""
    target_dates = dataset.target_end_dates.loc[dates]

    safe = target_dates < boundary

    retained = dates[safe.to_numpy()]

    purged = tuple(dates[~safe.to_numpy()])

    return retained, purged


def split_volatility_dataset(
    dataset: VolatilityDataset,
) -> TemporalSplit:
    """Split chronologically and purge overlapping forward targets.

    Training targets must end strictly before validation begins.

    Validation targets must end strictly before testing begins.

    Test labels are retained for independent out-of-sample evaluation.
    """
    _validate_dataset(dataset)

    current = dataset.config

    index = dataset.X.index

    count = len(index)

    train_count = floor(count * current.train_fraction)

    validation_count = floor(count * current.validation_fraction)

    validation_end = train_count + validation_count

    raw_train = index[:train_count]

    raw_validation = index[train_count:validation_end]

    test_dates = index[validation_end:]

    if len(raw_train) == 0 or len(raw_validation) == 0 or len(test_dates) == 0:
        raise ValueError("All temporal partitions must be nonempty.")

    train_dates, purged_train = _purge_partition(
        dataset,
        raw_train,
        raw_validation[0],
    )

    validation_dates, purged_validation = _purge_partition(
        dataset,
        raw_validation,
        test_dates[0],
    )

    if len(train_dates) < current.min_train_samples:
        raise ValueError("Insufficient training samples after target purging.")

    if len(validation_dates) < current.min_evaluation_samples:
        raise ValueError("Insufficient validation samples after target purging.")

    if len(test_dates) < current.min_evaluation_samples:
        raise ValueError("Insufficient independent test samples.")

    result = TemporalSplit(
        train=_make_partition(dataset, train_dates),
        validation=_make_partition(dataset, validation_dates),
        test=_make_partition(dataset, test_dates),
        purged_train_dates=purged_train,
        purged_validation_dates=purged_validation,
    )

    if result.original_count != dataset.sample_count:
        raise ValueError("Temporal partition counts do not reconcile.")

    if result.train.final_target_date >= result.validation.start_date:
        raise ValueError("Training labels overlap validation observations.")

    if result.validation.final_target_date >= result.test.start_date:
        raise ValueError("Validation labels overlap test observations.")

    return result
