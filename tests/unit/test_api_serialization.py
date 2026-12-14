"""Tests for financial JSON serialization."""

import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from quantscope.api.serialization import (
    frame_to_matrix,
    frame_to_records,
    series_to_points,
    to_json_safe,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (pd.NA, None),
        (pd.NaT, None),
        (True, True),
        (False, False),
        (np.bool_(True), True),
        (np.bool_(False), False),
        (10, 10),
        (np.int64(100), 100),
        (np.int32(20), 20),
        (np.uint64(1000), 1000),
        (1.25, 1.25),
        (np.float64(1.25), 1.25),
        (np.float32(1.25), 1.25),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        (np.float64(np.nan), None),
        (np.float64(np.inf), None),
        ("SPY", "SPY"),
        (date(2024, 12, 31), "2024-12-31"),
        (
            datetime(2024, 12, 31, 12, 30),
            "2024-12-31T12:30:00",
        ),
        (
            pd.Timestamp("2024-12-31"),
            "2024-12-31T00:00:00",
        ),
    ],
)
def test_scalar_serialization(value, expected):
    result = to_json_safe(value)

    assert result == expected

    assert json.dumps(result, allow_nan=False)


def test_numpy_integer_preserves_precision():
    value = np.int64(9_000_000_000_000_001)

    result = to_json_safe(value)

    assert isinstance(result, int)
    assert result == 9_000_000_000_000_001


def test_nested_json_serialization():
    value = {
        "symbol": "SPY",
        "metrics": {
            "volatility": np.float64(0.15),
            "sharpe": np.nan,
        },
        "values": [
            np.int64(10),
            np.bool_(True),
            (1, 2),
        ],
    }

    assert to_json_safe(value) == {
        "symbol": "SPY",
        "metrics": {
            "volatility": 0.15,
            "sharpe": None,
        },
        "values": [
            10,
            True,
            [1, 2],
        ],
    }


def test_dictionary_key_conversion():
    assert to_json_safe({1: "SPY"}) == {"1": "SPY"}


def test_duplicate_converted_dictionary_keys():
    with pytest.raises(ValueError):
        to_json_safe(
            {
                1: "SPY",
                "1": "AAPL",
            }
        )


def test_numpy_array_serialization():
    values = np.array(
        [
            [1.0, np.nan],
            [np.inf, 2.0],
        ]
    )

    assert to_json_safe(values) == [
        [1.0, None],
        [None, 2.0],
    ]


def test_empty_numpy_array():
    assert to_json_safe(np.array([])) == []


@pytest.mark.parametrize(
    "value",
    [
        object(),
        {1, 2},
        complex(1, 2),
    ],
)
def test_unsupported_serialization_types(value):
    with pytest.raises(TypeError):
        to_json_safe(value)


def test_dataframe_records():
    frame = pd.DataFrame(
        {
            "symbol": ["SPY", "AAPL"],
            "volatility": [0.15, np.nan],
            "volume": [1000, 2000],
        }
    )

    result = frame_to_records(frame)

    assert result == [
        {
            "symbol": "SPY",
            "volatility": 0.15,
            "volume": 1000,
        },
        {
            "symbol": "AAPL",
            "volatility": None,
            "volume": 2000,
        },
    ]


def test_dataframe_records_preserve_dates():
    frame = pd.DataFrame(
        {
            "date": [
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "close": [100.0, 101.0],
        }
    )

    records = frame_to_records(frame)

    assert records[0]["date"] == "2024-01-02"
    assert records[1]["date"] == "2024-01-03"


def test_empty_dataframe_records():
    assert frame_to_records(pd.DataFrame()) == []


def test_duplicate_dataframe_columns():
    frame = pd.DataFrame(
        [[1, 2]],
        columns=["price", "price"],
    )

    with pytest.raises(ValueError):
        frame_to_records(frame)


def test_invalid_dataframe_records_input():
    with pytest.raises(TypeError):
        frame_to_records([])


def test_dataframe_matrix():
    frame = pd.DataFrame(
        [
            [1.0, 0.5],
            [0.5, 1.0],
        ],
        index=["SPY", "AAPL"],
        columns=["SPY", "AAPL"],
    )

    result = frame_to_matrix(frame)

    assert result == {
        "index": ["SPY", "AAPL"],
        "columns": ["SPY", "AAPL"],
        "values": [
            [1.0, 0.5],
            [0.5, 1.0],
        ],
    }


def test_dataframe_matrix_with_missing_values():
    frame = pd.DataFrame(
        [[1.0, np.nan]],
        columns=["SPY", "AAPL"],
    )

    assert frame_to_matrix(frame)["values"] == [[1.0, None]]


def test_dataframe_matrix_preserves_index():
    frame = pd.DataFrame(
        {"SPY": [100.0]},
        index=pd.to_datetime(["2024-01-02"]),
    )

    result = frame_to_matrix(frame)

    assert result["index"] == ["2024-01-02T00:00:00"]


def test_invalid_dataframe_matrix_input():
    with pytest.raises(TypeError):
        frame_to_matrix([])


def test_series_points():
    series = pd.Series(
        [100.0, 101.0],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )

    assert series_to_points(series) == [
        {
            "index": "2024-01-02T00:00:00",
            "value": 100.0,
        },
        {
            "index": "2024-01-03T00:00:00",
            "value": 101.0,
        },
    ]


def test_series_points_with_missing_values():
    series = pd.Series(
        [np.nan, np.inf],
        index=["SPY", "AAPL"],
    )

    assert series_to_points(series) == [
        {"index": "SPY", "value": None},
        {"index": "AAPL", "value": None},
    ]


def test_empty_series_points():
    assert series_to_points(pd.Series(dtype="float64")) == []


def test_invalid_series_input():
    with pytest.raises(TypeError):
        series_to_points([])
