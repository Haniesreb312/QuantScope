"""Application-facing volatility forecasting service."""

from quantscope.analytics.exceptions import InsufficientDataError
from quantscope.analytics.market_data import get_price_matrix
from quantscope.api.config import APISettings
from quantscope.api.dependencies import validate_market_request
from quantscope.api.schemas.ml import (
    ForecastRequest,
    ForecastResponse,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.service import forecast_volatility


def execute_forecast(
    request: ForecastRequest,
    settings: APISettings,
) -> ForecastResponse:
    """Fit the selected model and forecast historical-origin volatility."""

    symbols = validate_market_request(
        [request.symbol],
        request.start,
        request.end,
        settings,
    )

    symbol = symbols[0]

    config = MLConfig(
        forecast_horizon=request.forecast_horizon,
        periods_per_year=request.periods_per_year,
        feature_windows=tuple(request.feature_windows),
        ewma_decay=request.ewma_decay,
        random_seed=request.random_seed,
        price_field=request.price_field,
    )

    prices = get_price_matrix(
        symbols=symbols,
        start=request.start,
        end=request.end,
        price_field=config.price_field,
    )[symbol]

    minimum_observations = (
        config.maximum_feature_window + config.forecast_horizon + config.min_train_samples + 1
    )

    if len(prices) < minimum_observations:
        raise InsufficientDataError(
            "Insufficient eligible historical observations for forecasting."
        )

    result = forecast_volatility(
        prices,
        config,
        symbol=symbol,
        model_name=request.model,
        training_window=request.training_window,
    )

    normalized_configuration = request.model_copy(update={"symbol": symbol})

    return ForecastResponse.model_validate(
        {
            **result.summary(),
            "configuration": normalized_configuration,
        }
    )
