"""Tests for market data persistence."""

from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from quantscope.ingestion.exceptions import (
    DataValidationError,
    StorageError,
)
from quantscope.ingestion.storage import (
    load_market_data,
    save_market_data,
)

START = date(2024, 1, 1)
END = date(2025, 1, 1)


@pytest.fixture
def isolated_storage(tmp_path):
    """Redirect financial storage to a temporary directory."""

    with patch("quantscope.ingestion.storage.get_settings") as mock_settings:
        mock_settings.return_value.processed_data_dir = tmp_path

        yield tmp_path


def test_save_market_data(
    valid_market_data,
    isolated_storage,
):
    path = save_market_data(
        valid_market_data,
        "AAPL",
        START,
        END,
    )

    assert path.exists()
    assert path.suffix == ".parquet"
    assert path.stat().st_size > 0

    assert path.parent.name == "AAPL"


def test_strict_parquet_round_trip(
    valid_market_data,
    isolated_storage,
):
    path = save_market_data(
        valid_market_data,
        "AAPL",
        START,
        END,
    )

    restored = load_market_data(path)

    pd.testing.assert_frame_equal(
        valid_market_data,
        restored,
        check_dtype=True,
        check_exact=True,
    )

    assert valid_market_data.equals(restored)


def test_datetime_precision_preserved(
    valid_market_data,
    isolated_storage,
):
    path = save_market_data(
        valid_market_data,
        "AAPL",
        START,
        END,
    )

    restored = load_market_data(path)

    assert str(restored["date"].dtype) == "datetime64[ms]"


def test_atomic_file_replacement(
    valid_market_data,
    isolated_storage,
):
    first_path = save_market_data(
        valid_market_data,
        "AAPL",
        START,
        END,
    )

    valid_market_data.loc[0, "close"] = 103.0

    second_path = save_market_data(
        valid_market_data,
        "AAPL",
        START,
        END,
    )

    assert first_path == second_path

    restored = load_market_data(second_path)

    assert restored.loc[0, "close"] == 103.0


def test_no_temporary_files_remaining(
    valid_market_data,
    isolated_storage,
):
    path = save_market_data(
        valid_market_data,
        "AAPL",
        START,
        END,
    )

    assert not list(path.parent.glob("*.tmp"))


def test_reject_unexpected_symbol(
    valid_market_data,
    isolated_storage,
):
    with pytest.raises(
        StorageError,
        match="unexpected symbols",
    ):
        save_market_data(
            valid_market_data,
            "MSFT",
            START,
            END,
        )


def test_reject_out_of_range_dates(
    valid_market_data,
    isolated_storage,
):
    valid_market_data.loc[0, "date"] = pd.Timestamp("2023-12-29")

    with pytest.raises(
        StorageError,
        match="unexpected trading dates",
    ):
        save_market_data(
            valid_market_data,
            "AAPL",
            START,
            END,
        )


def test_reject_invalid_market_data(
    valid_market_data,
    isolated_storage,
):
    valid_market_data.loc[0, "close"] = -100.0

    with pytest.raises(DataValidationError):
        save_market_data(
            valid_market_data,
            "AAPL",
            START,
            END,
        )


def test_load_nonexistent_file(tmp_path):
    with pytest.raises(
        StorageError,
        match="Failed to load",
    ):
        load_market_data(tmp_path / "nonexistent.parquet")


def test_load_corrupted_file(tmp_path):
    path = tmp_path / "corrupted.parquet"

    path.write_text(
        "This is not a valid Parquet file",
        encoding="utf-8",
    )

    with pytest.raises(StorageError):
        load_market_data(path)


def test_load_invalid_dataset(tmp_path):
    path = tmp_path / "invalid.parquet"

    pd.DataFrame({"invalid_column": [1, 2, 3]}).to_parquet(path, index=False)

    with pytest.raises(DataValidationError):
        load_market_data(path)


def test_failed_write_cleans_temporary_file(
    valid_market_data,
    isolated_storage,
):
    def simulate_failed_write(self, path, *args, **kwargs):
        path.write_bytes(b"partial financial data")
        raise OSError("Simulated disk write failure")

    with (
        patch.object(
            pd.DataFrame,
            "to_parquet",
            simulate_failed_write,
        ),
        pytest.raises(
            StorageError,
            match="Failed to save",
        ),
    ):
        save_market_data(
            valid_market_data,
            "AAPL",
            START,
            END,
        )

    assert not list(isolated_storage.rglob("*.tmp"))
    assert not list(isolated_storage.rglob("*.parquet"))
