"""Initial supported financial asset universe."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Asset:
    """Metadata for a supported financial asset."""

    symbol: str
    name: str
    asset_type: str
    sector: str
    currency: str = "USD"


ASSETS: tuple[Asset, ...] = (
    Asset("AAPL", "Apple Inc.", "equity", "Technology"),
    Asset("MSFT", "Microsoft Corporation", "equity", "Technology"),
    Asset("NVDA", "NVIDIA Corporation", "equity", "Technology"),
    Asset("GOOGL", "Alphabet Inc.", "equity", "Communication Services"),
    Asset("AMZN", "Amazon.com Inc.", "equity", "Consumer Discretionary"),
    Asset("META", "Meta Platforms Inc.", "equity", "Communication Services"),
    Asset("JPM", "JPMorgan Chase & Co.", "equity", "Financials"),
    Asset("GS", "Goldman Sachs Group Inc.", "equity", "Financials"),
    Asset("JNJ", "Johnson & Johnson", "equity", "Healthcare"),
    Asset("XOM", "Exxon Mobil Corporation", "equity", "Energy"),
    Asset("SPY", "SPDR S&P 500 ETF Trust", "etf", "Broad Market"),
    Asset("QQQ", "Invesco QQQ Trust", "etf", "Growth"),
    Asset("GLD", "SPDR Gold Shares", "etf", "Commodities"),
    Asset("TLT", "iShares 20+ Year Treasury Bond ETF", "etf", "Fixed Income"),
    Asset("IWM", "iShares Russell 2000 ETF", "etf", "Small Cap"),
)

ASSET_REGISTRY = {asset.symbol: asset for asset in ASSETS}


def get_asset(symbol: str) -> Asset:
    """Return metadata for a supported asset."""

    normalized_symbol = symbol.strip().upper()

    if normalized_symbol not in ASSET_REGISTRY:
        raise ValueError(f"Unsupported asset: {normalized_symbol}")

    return ASSET_REGISTRY[normalized_symbol]


def get_symbols() -> list[str]:
    """Return all supported asset symbols."""

    return list(ASSET_REGISTRY)
