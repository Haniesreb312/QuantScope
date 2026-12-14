"""JSON-safe serialization for numerical financial results."""

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def to_json_safe(value: Any) -> Any:
    """Convert supported financial objects into JSON-safe values."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, (float, np.floating)):
        number = float(value)

        return number if math.isfinite(number) else None

    if isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()

    if isinstance(value, dict):
        result = {}

        for key, item in value.items():
            normalized_key = str(key)

            if normalized_key in result:
                raise ValueError("Duplicate JSON object key after conversion.")

            result[normalized_key] = to_json_safe(item)

        return result

    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())

    raise TypeError(f"Unsupported JSON serialization type: {type(value).__name__}")


def frame_to_records(
    frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Serialize a DataFrame into ordered JSON records."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if frame.columns.has_duplicates:
        raise ValueError("Cannot serialize duplicate DataFrame columns.")

    return to_json_safe(frame.to_dict(orient="records"))


def frame_to_matrix(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """Serialize a labeled numerical matrix."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    return {
        "index": to_json_safe(frame.index.tolist()),
        "columns": to_json_safe(frame.columns.tolist()),
        "values": to_json_safe(frame.to_numpy().tolist()),
    }


def series_to_points(
    series: pd.Series,
) -> list[dict[str, Any]]:
    """Serialize an indexed Series into chart-friendly points."""
    if not isinstance(series, pd.Series):
        raise TypeError("Expected a pandas Series.")

    return [
        {
            "index": to_json_safe(index),
            "value": to_json_safe(value),
        }
        for index, value in series.items()
    ]
