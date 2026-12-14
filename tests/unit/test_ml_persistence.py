"""Tests for trusted financial model artifact persistence."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.models import (
    MODEL_NAMES,
    fit_all_volatility_models,
)
from quantscope.ml.persistence import (
    ARTIFACT_SCHEMA_VERSION,
    METADATA_FILENAME,
    MODEL_FILENAME,
    inspect_model_artifact,
    load_volatility_model,
    runtime_versions,
    save_volatility_model,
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

    returns = generator.normal(
        loc=0.0003,
        scale=0.015 + 0.008 * np.sin(np.arange(599) / 30.0),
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
            periods=600,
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


@pytest.fixture
def artifact(tmp_path, models):
    return save_volatility_model(
        models["ridge"],
        tmp_path / "ridge",
    )


def update_metadata(directory, key, value):
    path = directory / METADATA_FILENAME

    metadata = json.loads(path.read_text(encoding="utf-8"))

    metadata[key] = value

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_round_trip(
    tmp_path,
    models,
    split,
    name,
):
    original = models[name]

    destination = save_volatility_model(
        original,
        tmp_path / name,
    )

    restored = load_volatility_model(
        destination,
        trusted=True,
    )

    assert restored.name == original.name
    assert restored.config == original.config

    assert restored.feature_columns == original.feature_columns

    assert restored.training_start == original.training_start

    assert restored.training_end == original.training_end

    assert restored.training_target_end == original.training_target_end

    assert restored.training_sample_count == original.training_sample_count

    pd.testing.assert_series_equal(
        original.predict(split.validation.X),
        restored.predict(split.validation.X),
        check_exact=True,
    )


def test_expected_artifact_files(artifact):
    assert {path.name for path in artifact.iterdir()} == {
        MODEL_FILENAME,
        METADATA_FILENAME,
    }


def test_artifact_metadata(artifact, models):
    result = inspect_model_artifact(artifact)

    assert result["schema_version"] == ARTIFACT_SCHEMA_VERSION

    assert result["model_file"] == MODEL_FILENAME

    assert result["runtime_versions"] == runtime_versions()

    assert len(result["sha256"]) == 64

    assert result["model"]["model_name"] == "ridge"

    assert result["model"]["target_transform"] == "log1p"

    assert result["model"]["feature_columns"] == list(models["ridge"].feature_columns)


def test_artifact_size_metadata(artifact):
    result = inspect_model_artifact(artifact)

    assert result["model_size_bytes"] == (artifact / MODEL_FILENAME).stat().st_size


def test_artifact_creation_timestamp(artifact):
    result = inspect_model_artifact(artifact)

    timestamp = pd.Timestamp(result["created_at"])

    assert timestamp.tz is not None


def test_string_path_supported(tmp_path, models):
    destination = str(tmp_path / "nested" / "ridge")

    path = save_volatility_model(
        models["ridge"],
        destination,
    )

    restored = load_volatility_model(
        str(path),
        trusted=True,
    )

    assert restored.name == "ridge"


def test_existing_artifact_not_overwritten(
    artifact,
    models,
):
    before = (artifact / MODEL_FILENAME).read_bytes()

    with pytest.raises(FileExistsError):
        save_volatility_model(
            models["ridge"],
            artifact,
        )

    assert (artifact / MODEL_FILENAME).read_bytes() == before


def test_explicit_trust_required(artifact):
    with pytest.raises(
        ValueError,
        match="Explicit trust",
    ):
        load_volatility_model(artifact)


@pytest.mark.parametrize("trusted", [False, None, 1, "yes"])
def test_invalid_trust_values(artifact, trusted):
    with pytest.raises(ValueError):
        load_volatility_model(
            artifact,
            trusted=trusted,
        )


def test_inspection_does_not_deserialize(
    artifact,
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("Inspection attempted deserialization.")

    monkeypatch.setattr(
        "quantscope.ml.persistence.joblib.load",
        forbidden,
    )

    result = inspect_model_artifact(artifact)

    assert result["model"]["model_name"] == "ridge"


def test_checksum_corruption_rejected(
    artifact,
    monkeypatch,
):
    path = artifact / MODEL_FILENAME

    contents = bytearray(path.read_bytes())
    contents[len(contents) // 2] ^= 0xFF

    path.write_bytes(contents)

    def forbidden(*args, **kwargs):
        pytest.fail("Corrupted artifact was deserialized.")

    monkeypatch.setattr(
        "quantscope.ml.persistence.joblib.load",
        forbidden,
    )

    with pytest.raises(ValueError, match="checksum"):
        load_volatility_model(
            artifact,
            trusted=True,
        )


def test_size_corruption_rejected(artifact):
    path = artifact / MODEL_FILENAME

    path.write_bytes(path.read_bytes() + b"corruption")

    with pytest.raises(ValueError, match="size"):
        inspect_model_artifact(artifact)


def test_missing_model_file(artifact):
    (artifact / MODEL_FILENAME).unlink()

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_missing_metadata_file(artifact):
    (artifact / METADATA_FILENAME).unlink()

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_missing_artifact_directory(tmp_path):
    with pytest.raises(ValueError):
        inspect_model_artifact(tmp_path / "missing")


def test_invalid_metadata_json(artifact):
    path = artifact / METADATA_FILENAME

    path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_non_object_metadata(artifact):
    path = artifact / METADATA_FILENAME

    path.write_text(
        "[]",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_schema_version_mismatch(artifact):
    update_metadata(
        artifact,
        "schema_version",
        999,
    )

    with pytest.raises(ValueError, match="schema"):
        inspect_model_artifact(artifact)


def test_boolean_schema_version_rejected(artifact):
    update_metadata(
        artifact,
        "schema_version",
        True,
    )

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_unexpected_model_filename(artifact):
    update_metadata(
        artifact,
        "model_file",
        "../other.joblib",
    )

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_runtime_version_mismatch(
    artifact,
    monkeypatch,
):
    versions = runtime_versions()

    versions["scikit_learn"] = "0.0.0"

    update_metadata(
        artifact,
        "runtime_versions",
        versions,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Incompatible artifact was deserialized.")

    monkeypatch.setattr(
        "quantscope.ml.persistence.joblib.load",
        forbidden,
    )

    with pytest.raises(ValueError, match="incompatible"):
        load_volatility_model(
            artifact,
            trusted=True,
        )


def test_model_metadata_mismatch(artifact):
    metadata = inspect_model_artifact(artifact)

    changed = metadata["model"].copy()

    changed["training_sample_count"] += 1

    update_metadata(
        artifact,
        "model",
        changed,
    )

    with pytest.raises(
        ValueError,
        match="metadata does not match",
    ):
        load_volatility_model(
            artifact,
            trusted=True,
        )


def test_missing_runtime_metadata(artifact):
    update_metadata(
        artifact,
        "runtime_versions",
        None,
    )

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_missing_model_metadata(artifact):
    update_metadata(
        artifact,
        "model",
        None,
    )

    with pytest.raises(ValueError):
        inspect_model_artifact(artifact)


def test_invalid_model(tmp_path):
    with pytest.raises(ValueError):
        save_volatility_model(
            None,
            tmp_path / "invalid",
        )


def test_invalid_feature_schema(tmp_path, models):
    invalid = replace(
        models["ridge"],
        feature_columns=("invalid",),
    )

    with pytest.raises(ValueError):
        save_volatility_model(
            invalid,
            tmp_path / "invalid",
        )


def test_invalid_training_chronology(tmp_path, models):
    original = models["ridge"]

    invalid = replace(
        original,
        training_target_end=original.training_end,
    )

    with pytest.raises(ValueError):
        save_volatility_model(
            invalid,
            tmp_path / "invalid",
        )


def test_invalid_sample_count(tmp_path, models):
    invalid = replace(
        models["ridge"],
        training_sample_count=1,
    )

    with pytest.raises(ValueError):
        save_volatility_model(
            invalid,
            tmp_path / "invalid",
        )


def test_model_size_limit(
    artifact,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.ml.persistence.MAX_ARTIFACT_BYTES",
        1,
    )

    with pytest.raises(ValueError, match="size"):
        inspect_model_artifact(artifact)


def test_metadata_size_limit(
    artifact,
    monkeypatch,
):
    monkeypatch.setattr(
        "quantscope.ml.persistence.MAX_METADATA_BYTES",
        1,
    )

    with pytest.raises(ValueError, match="size"):
        inspect_model_artifact(artifact)


def test_failed_save_cleans_temporary_files(
    tmp_path,
    models,
    monkeypatch,
):
    def fail(*args, **kwargs):
        raise OSError("Simulated storage failure.")

    monkeypatch.setattr(
        "quantscope.ml.persistence.joblib.dump",
        fail,
    )

    with pytest.raises(OSError):
        save_volatility_model(
            models["ridge"],
            tmp_path / "ridge",
        )

    assert list(tmp_path.iterdir()) == []


def test_loaded_model_preserves_chronology(
    artifact,
    split,
):
    restored = load_volatility_model(
        artifact,
        trusted=True,
    )

    with pytest.raises(
        ValueError,
        match="training target availability",
    ):
        restored.predict(split.train.X)


def test_no_temporary_directories_after_success(
    artifact,
):
    assert list(artifact.parent.iterdir()) == [artifact]
