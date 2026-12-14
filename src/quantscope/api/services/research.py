"""Application-facing historical forecasting research service."""

from quantscope.analytics.exceptions import InsufficientDataError
from quantscope.analytics.market_data import get_price_matrix
from quantscope.api.config import APISettings
from quantscope.api.dependencies import validate_market_request
from quantscope.api.errors import APIError
from quantscope.api.schemas.research import (
    ResearchRequest,
    ResearchResponse,
    ResearchSummary,
)
from quantscope.api.serialization import (
    frame_to_records,
    to_json_safe,
)
from quantscope.api.services.portfolio import (
    serialize_portfolio_matrix,
)
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.experiment import run_volatility_experiment
from quantscope.ml.splitting import split_volatility_dataset

MAX_RESEARCH_OBSERVATIONS = 2000
MIN_RESEARCH_OBSERVATIONS = 500


def execute_research(
    request: ResearchRequest,
    settings: APISettings,
) -> ResearchResponse:
    """Run a bounded historical volatility forecasting experiment."""

    symbols = validate_market_request(
        [request.symbol],
        request.start,
        request.end,
        settings,
    )

    symbol = symbols[0]

    config = MLConfig(
        forecast_horizon=request.forecast_horizon,
        price_field=request.price_field,
    )

    prices = get_price_matrix(
        symbols=symbols,
        start=request.start,
        end=request.end,
        price_field=config.price_field,
    )[symbol]

    if len(prices) > MAX_RESEARCH_OBSERVATIONS:
        raise APIError(
            422,
            "workload_limit_exceeded",
            "Historical research exceeds the supported observation limit.",
        )

    if len(prices) < MIN_RESEARCH_OBSERVATIONS:
        raise InsufficientDataError("Historical research requires additional observations.")

    try:
        dataset = build_volatility_dataset(
            prices,
            config,
        )

        split = split_volatility_dataset(dataset)

    except ValueError as exc:
        raise InsufficientDataError(
            "Insufficient eligible observations for chronological research."
        ) from exc

    if split.train.sample_count < config.min_train_samples:
        raise InsufficientDataError("Insufficient eligible training observations.")

    result = run_volatility_experiment(
        prices,
        config,
        retrain_interval=request.retrain_interval,
        rolling_train_samples=request.rolling_train_samples,
    )

    normalized_configuration = request.model_copy(update={"symbol": symbol})

    return ResearchResponse(
        configuration=normalized_configuration,
        summary=ResearchSummary.model_validate(to_json_safe(result.summary())),
        validation_candidates=frame_to_records(result.validation_candidates),
        test_metrics=frame_to_records(result.test_metrics.rename_axis("model").reset_index()),
        test_actual=serialize_portfolio_matrix(result.test_actual.to_frame(name="actual")),
        test_forecasts=serialize_portfolio_matrix(result.test_forecasts),
        test_training_history=frame_to_records(result.test_training_history),
    )
