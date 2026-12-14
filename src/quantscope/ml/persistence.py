"""Trusted local persistence for fitted volatility forecasting models."""

import hashlib
import json
import platform
import shutil
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.utils.validation import check_is_fitted

from quantscope.ml.config import MLConfig
from quantscope.ml.features import feature_names
from quantscope.ml.models import (
    MODEL_NAMES,
    TrainedVolatilityModel,
)

ARTIFACT_SCHEMA_VERSION = 1

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"

MAX_ARTIFACT_BYTES = 100 * 1024 * 1024
MAX_METADATA_BYTES = 256 * 1024


def runtime_versions() -> dict[str, str]:
    """Return library versions relevant to artifact compatibility."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def _sha256_file(path: Path) -> str:
    """Calculate a file checksum without loading the entire file."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _validate_model(model: TrainedVolatilityModel) -> None:
    """Validate the fitted model and its training metadata."""
    if not isinstance(model, TrainedVolatilityModel):
        raise ValueError("A trained volatility model is required.")

    if model.name not in MODEL_NAMES:
        raise ValueError("Unsupported persisted model.")

    if not isinstance(model.config, MLConfig):
        raise ValueError("Invalid persisted model configuration.")

    if model.feature_columns != feature_names(model.config):
        raise ValueError("Invalid persisted feature schema.")

    dates = (
        model.training_start,
        model.training_end,
        model.training_target_end,
    )

    for value in dates:
        if not isinstance(value, pd.Timestamp) or pd.isna(value) or value.tz is not None:
            raise ValueError("Invalid persisted training date.")

    if not (model.training_start <= model.training_end < model.training_target_end):
        raise ValueError("Invalid persisted training chronology.")

    if (
        isinstance(model.training_sample_count, bool)
        or not isinstance(model.training_sample_count, int)
        or model.training_sample_count < model.config.min_train_samples
    ):
        raise ValueError("Invalid persisted training sample count.")

    check_is_fitted(model.estimator)

    if model.estimator.n_features_in_ != len(model.feature_columns):
        raise ValueError("Estimator feature count does not match metadata.")


def _model_metadata(
    model: TrainedVolatilityModel,
) -> dict:
    """Construct canonical financial model metadata."""
    config = asdict(model.config)

    config["feature_windows"] = list(config["feature_windows"])

    return {
        "model_name": model.name,
        "config": config,
        "feature_columns": list(model.feature_columns),
        "training_start": model.training_start.isoformat(),
        "training_end": model.training_end.isoformat(),
        "training_target_end": model.training_target_end.isoformat(),
        "training_sample_count": model.training_sample_count,
        "target_transform": "log1p",
    }


def _read_metadata(path: Path) -> dict:
    """Read bounded JSON artifact metadata."""
    if not path.is_file() or path.is_symlink():
        raise ValueError("Artifact metadata file is missing or invalid.")

    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Artifact metadata size limit exceeded.")

    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid artifact metadata.") from exc

    if not isinstance(metadata, dict):
        raise ValueError("Artifact metadata must be an object.")

    return metadata


def save_volatility_model(
    model: TrainedVolatilityModel,
    directory: str | Path,
) -> Path:
    """Save a fitted model and its metadata to a new local directory.

    Existing artifact directories are not overwritten.

    Files are written into a temporary sibling directory before the
    completed artifact is moved into its final destination.
    """
    _validate_model(model)

    destination = Path(directory)

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Artifact destination already exists: {destination}")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=".volatility-",
            dir=destination.parent,
        )
    )

    try:
        model_path = temporary / MODEL_FILENAME

        joblib.dump(
            model,
            model_path,
            compress=3,
        )

        size = model_path.stat().st_size

        if not 0 < size <= MAX_ARTIFACT_BYTES:
            raise ValueError("Invalid model artifact size.")

        metadata = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "runtime_versions": runtime_versions(),
            "model_file": MODEL_FILENAME,
            "model_size_bytes": size,
            "sha256": _sha256_file(model_path),
            "model": _model_metadata(model),
        }

        metadata_path = temporary / METADATA_FILENAME

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        if metadata_path.stat().st_size > MAX_METADATA_BYTES:
            raise ValueError("Artifact metadata size limit exceeded.")

        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Artifact destination already exists.")

        temporary.rename(destination)

    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    return destination


def inspect_model_artifact(
    directory: str | Path,
) -> dict:
    """Inspect metadata and integrity without deserializing a model."""
    root = Path(directory)

    if not root.is_dir() or root.is_symlink():
        raise ValueError("Invalid artifact directory.")

    metadata = _read_metadata(root / METADATA_FILENAME)

    if (
        type(metadata.get("schema_version")) is not int
        or metadata["schema_version"] != ARTIFACT_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported artifact schema version.")

    if metadata.get("model_file") != MODEL_FILENAME:
        raise ValueError("Unexpected artifact model filename.")

    model_path = root / MODEL_FILENAME

    if not model_path.is_file() or model_path.is_symlink():
        raise ValueError("Artifact model file is missing or invalid.")

    size = model_path.stat().st_size

    if not 0 < size <= MAX_ARTIFACT_BYTES:
        raise ValueError("Invalid model artifact size.")

    declared_size = metadata.get("model_size_bytes")

    if type(declared_size) is not int or declared_size != size:
        raise ValueError("Artifact file size does not match metadata.")

    if metadata.get("sha256") != _sha256_file(model_path):
        raise ValueError("Artifact checksum verification failed.")

    if not isinstance(metadata.get("model"), dict):
        raise ValueError("Artifact model metadata is missing.")

    if not isinstance(metadata.get("runtime_versions"), dict):
        raise ValueError("Artifact runtime metadata is missing.")

    return metadata


def load_volatility_model(
    directory: str | Path,
    *,
    trusted: bool = False,
) -> TrainedVolatilityModel:
    """Reload a trusted, locally generated forecasting artifact.

    WARNING: Joblib deserialization can execute arbitrary code.
    Only load artifacts whose origin is independently trusted.

    Checksums protect against accidental corruption, not malicious
    artifacts whose contents and metadata have both been replaced.
    """
    if trusted is not True:
        raise ValueError("Explicit trust is required before model deserialization.")

    root = Path(directory)

    metadata = inspect_model_artifact(root)

    if metadata["runtime_versions"] != runtime_versions():
        raise ValueError("Artifact runtime versions are incompatible.")

    model = joblib.load(root / MODEL_FILENAME)

    _validate_model(model)

    if metadata["model"] != _model_metadata(model):
        raise ValueError("Artifact model metadata does not match.")

    return model
