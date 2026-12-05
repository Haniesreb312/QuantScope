"""Tests for the supported financial asset universe."""

import pytest

from quantscope.ingestion.universe import (
    ASSETS,
    get_asset,
    get_symbols,
)


def test_asset_count():
    assert len(ASSETS) == 15


def test_unique_symbols():
    symbols = get_symbols()

    assert len(symbols) == len(set(symbols))


def test_get_existing_asset():
    asset = get_asset("AAPL")

    assert asset.symbol == "AAPL"
    assert asset.name == "Apple Inc."
    assert asset.asset_type == "equity"
    assert asset.currency == "USD"


def test_symbol_normalization():
    asset = get_asset("  aapl  ")

    assert asset.symbol == "AAPL"


def test_unknown_asset():
    with pytest.raises(
        ValueError,
        match="Unsupported asset",
    ):
        get_asset("UNKNOWN")


def test_empty_symbol():
    with pytest.raises(ValueError):
        get_asset("")


def test_etf_metadata():
    asset = get_asset("SPY")

    assert asset.asset_type == "etf"
    assert asset.currency == "USD"


def test_all_assets_have_metadata():
    for asset in ASSETS:
        assert asset.symbol
        assert asset.name
        assert asset.asset_type
        assert asset.sector
        assert asset.currency
