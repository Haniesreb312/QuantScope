"""Unit tests for historical financial database loading."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from quantscope.database.exceptions import DatabaseError
from quantscope.database.loader import (
    LoadResult,
    discover_market_files,
    load_historical_market_data,
    prepare_price_records,
)

START = date(2024, 1, 1)
END = date(2025, 1, 1)
FILENAME = "2024-01-01_2025-01-01.parquet"

LOADER = "quantscope.database.loader"


@pytest.fixture
def sample_prices():
    """Create synthetic financial observations."""

    return pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL"],
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]).astype("datetime64[ms]"),
            "open": [100.0, 102.0],
            "high": [105.0, 107.0],
            "low": [98.0, 101.0],
            "close": [103.0, 106.0],
            "adjusted_close": [102.5, 105.5],
            "volume": [1000000, 1200000],
            "dividends": [0.0, 0.25],
            "stock_splits": [0.0, 0.0],
            "currency": ["USD", "USD"],
            "source": ["yfinance", "yfinance"],
        }
    )


@pytest.fixture
def dataset_directory(tmp_path):
    """Create an isolated historical dataset directory."""

    processed = tmp_path / "processed"
    root = processed / "market" / "daily"

    for symbol in ("AAPL", "MSFT", "SPY"):
        directory = root / symbol
        directory.mkdir(parents=True)
        (directory / FILENAME).touch()

    with patch(
        f"{LOADER}.get_settings",
        return_value=SimpleNamespace(processed_data_dir=processed),
    ):
        yield root


def test_discover_single_dataset(dataset_directory):
    files = discover_market_files(
        ["AAPL"],
        START,
        END,
    )

    assert files == {"AAPL": dataset_directory / "AAPL" / FILENAME}


def test_discover_multiple_datasets(dataset_directory):
    files = discover_market_files(
        ["AAPL", "MSFT", "SPY"],
        START,
        END,
    )

    assert list(files) == ["AAPL", "MSFT", "SPY"]
    assert all(path.is_file() for path in files.values())


def test_discover_normalizes_symbols(dataset_directory):
    files = discover_market_files(
        [" aapl "],
        START,
        END,
    )

    assert list(files) == ["AAPL"]


def test_discover_invalid_date_range():
    with pytest.raises(ValueError):
        discover_market_files(["AAPL"], END, START)


def test_discover_equal_dates():
    with pytest.raises(ValueError):
        discover_market_files(["AAPL"], START, START)


def test_discover_empty_symbols():
    with pytest.raises(ValueError):
        discover_market_files([], START, END)


def test_discover_duplicate_symbols(dataset_directory):
    with pytest.raises(ValueError, match="Duplicate"):
        discover_market_files(
            ["AAPL", "aapl"],
            START,
            END,
        )


def test_discover_missing_dataset(dataset_directory):
    with pytest.raises(FileNotFoundError):
        discover_market_files(["NVDA"], START, END)


def test_discover_unsupported_symbol(dataset_directory):
    with pytest.raises(ValueError):
        discover_market_files(
            ["UNKNOWN"],
            START,
            END,
        )


def test_discover_ignores_overlapping_period(
    dataset_directory,
):
    overlapping = dataset_directory / "AAPL" / "2020-01-01_2025-01-01.parquet"

    overlapping.touch()

    files = discover_market_files(
        ["AAPL"],
        START,
        END,
    )

    assert files["AAPL"].name == FILENAME
    assert files["AAPL"] != overlapping


def test_prepare_price_records(sample_prices):
    records = prepare_price_records(
        sample_prices,
        "AAPL",
        7,
        START,
        END,
    )

    assert len(records) == 2

    assert records[0] == {
        "asset_id": 7,
        "trading_date": date(2024, 1, 2),
        "open": 100.0,
        "high": 105.0,
        "low": 98.0,
        "close": 103.0,
        "adjusted_close": 102.5,
        "volume": 1000000,
        "dividends": 0.0,
        "stock_splits": 0.0,
        "source": "yfinance",
    }


def test_prepare_records_uses_native_types(sample_prices):
    record = prepare_price_records(
        sample_prices,
        "AAPL",
        7,
        START,
        END,
    )[0]

    assert type(record["trading_date"]) is date
    assert type(record["volume"]) is int

    for column in (
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "dividends",
        "stock_splits",
    ):
        assert type(record[column]) is float


def test_prepare_preserves_corporate_actions(sample_prices):
    sample_prices.loc[1, "stock_splits"] = 2.0

    records = prepare_price_records(
        sample_prices,
        "AAPL",
        7,
        START,
        END,
    )

    assert records[1]["dividends"] == 0.25
    assert records[1]["stock_splits"] == 2.0


def test_prepare_rejects_wrong_symbol(sample_prices):
    sample_prices.loc[0, "symbol"] = "MSFT"

    with pytest.raises(DatabaseError, match="Unexpected symbol"):
        prepare_price_records(
            sample_prices,
            "AAPL",
            7,
            START,
            END,
        )


def test_prepare_rejects_wrong_currency(sample_prices):
    sample_prices.loc[0, "currency"] = "EUR"

    with pytest.raises(DatabaseError, match="Currency mismatch"):
        prepare_price_records(
            sample_prices,
            "AAPL",
            7,
            START,
            END,
        )


def test_prepare_rejects_date_before_start(sample_prices):
    sample_prices.loc[0, "date"] = pd.Timestamp("2023-12-29")

    with pytest.raises(DatabaseError, match="Out-of-range"):
        prepare_price_records(
            sample_prices,
            "AAPL",
            7,
            START,
            END,
        )


def test_prepare_rejects_exclusive_end(sample_prices):
    sample_prices.loc[1, "date"] = pd.Timestamp(END)

    with pytest.raises(DatabaseError, match="Out-of-range"):
        prepare_price_records(
            sample_prices,
            "AAPL",
            7,
            START,
            END,
        )


def test_prepare_accepts_inclusive_start(sample_prices):
    sample_prices.loc[0, "date"] = pd.Timestamp(START)

    records = prepare_price_records(
        sample_prices,
        "AAPL",
        7,
        START,
        END,
    )

    assert records[0]["trading_date"] == START


@pytest.fixture
def mocked_loading_pipeline(sample_prices, tmp_path):
    """Mock database operations while retaining loader logic."""

    session = MagicMock()

    path = tmp_path / FILENAME

    with (
        patch(
            f"{LOADER}.discover_market_files",
            return_value={"AAPL": path},
        ) as discover,
        patch(f"{LOADER}.session_scope") as scope,
        patch(
            f"{LOADER}.upsert_assets",
            return_value={"AAPL": 7},
        ) as assets,
        patch(
            f"{LOADER}.load_market_data",
            return_value=sample_prices,
        ) as read_data,
        patch(
            f"{LOADER}.upsert_daily_prices",
            return_value=2,
        ) as prices,
        patch(
            f"{LOADER}.get_asset_count",
            return_value=15,
        ),
        patch(
            f"{LOADER}.get_daily_price_count",
            return_value=2,
        ),
    ):
        scope.return_value.__enter__.return_value = session

        yield SimpleNamespace(
            session=session,
            scope=scope,
            discover=discover,
            assets=assets,
            read_data=read_data,
            prices=prices,
            path=path,
        )


def test_successful_historical_load(mocked_loading_pipeline):
    pipeline = mocked_loading_pipeline

    result = load_historical_market_data(
        START,
        END,
        symbols=["AAPL"],
        batch_size=500,
    )

    assert isinstance(result, LoadResult)
    assert result.requested_assets == 1
    assert result.processed_assets == 1
    assert result.source_records == 2
    assert result.affected_records == 2
    assert result.unchanged_records == 0
    assert result.database_assets == 15
    assert result.database_records == 2
    assert result.elapsed_seconds >= 0

    pipeline.assets.assert_called_once_with(pipeline.session)

    pipeline.read_data.assert_called_once_with(pipeline.path)

    kwargs = pipeline.prices.call_args.kwargs

    assert kwargs["session"] is pipeline.session
    assert kwargs["batch_size"] == 500
    assert len(kwargs["records"]) == 2

    pipeline.scope.return_value.__exit__.assert_called_once_with(
        None,
        None,
        None,
    )


def test_unchanged_historical_load(mocked_loading_pipeline):
    mocked_loading_pipeline.prices.return_value = 0

    result = load_historical_market_data(
        START,
        END,
        symbols=["AAPL"],
    )

    assert result.affected_records == 0
    assert result.unchanged_records == 2


def test_partially_changed_load(mocked_loading_pipeline):
    mocked_loading_pipeline.prices.return_value = 1

    result = load_historical_market_data(
        START,
        END,
        symbols=["AAPL"],
    )

    assert result.affected_records == 1
    assert result.unchanged_records == 1


def test_load_defaults_to_supported_universe(
    mocked_loading_pipeline,
):
    with patch(
        f"{LOADER}.get_symbols",
        return_value=["AAPL"],
    ) as get_symbols:
        load_historical_market_data(
            START,
            END,
        )

        get_symbols.assert_called_once()

    mocked_loading_pipeline.discover.assert_called_once_with(
        ["AAPL"],
        START,
        END,
    )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_load_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="Batch size"):
        load_historical_market_data(
            START,
            END,
            batch_size=batch_size,
        )


def test_load_propagates_database_failure(
    mocked_loading_pipeline,
):
    pipeline = mocked_loading_pipeline

    pipeline.prices.side_effect = DatabaseError("Synthetic database failure")

    with pytest.raises(
        DatabaseError,
        match="Synthetic database failure",
    ):
        load_historical_market_data(
            START,
            END,
            symbols=["AAPL"],
        )

    exit_args = pipeline.scope.return_value.__exit__.call_args.args

    assert exit_args[0] is DatabaseError


def test_load_propagates_missing_dataset(
    mocked_loading_pipeline,
):
    pipeline = mocked_loading_pipeline

    pipeline.discover.side_effect = FileNotFoundError("Missing dataset")

    with pytest.raises(FileNotFoundError):
        load_historical_market_data(
            START,
            END,
            symbols=["AAPL"],
        )

    pipeline.scope.assert_not_called()
