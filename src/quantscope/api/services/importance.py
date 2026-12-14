"""Application-facing volatility model interpretation service."""

from quantscope.analytics.exceptions import InsufficientDataError
from quantscope.analytics.market_data import get_price_matrix
from quantscope.api.config import APISettings
from quantscope.api.dependencies import validate_market_request
from quantscope.api.errors import APIError
from quantscope.api.schemas.importance import (
    ImportanceRequest,
    ImportanceResponse,
    NativeImportanceResponse,
    PermutationImportanceResponse,
)
from quantscope.api.serialization import frame_to_records
from quantscope.ml.config import MLConfig
from quantscope.ml.dataset import build_volatility_dataset
from quantscope.ml.interpretability import (
    calculate_native_importance,
    calculate_permutation_importance,
)
from quantscope.ml.models import fit_volatility_model
from quantscope.ml.splitting import (
    DatasetPartition,
    split_volatility_dataset,
)

MAX_IMPORTANCE_OBSERVATIONS = 2000
MIN_IMPORTANCE_OBSERVATIONS = 500


def execute_importance(
    request: ImportanceRequest,
    settings: APISettings,
) -> ImportanceResponse:
    """Interpret a model using historical validation observations."""

    symbols = validate_market_request(
        [request.symbol],
        request.start,
        request.end,
        settings,
    )

    symbol = symbols[0]

    config = MLConfig(
        forecast_horizon=request.forecast_horizon,
        random_seed=request.random_seed,
        price_field=request.price_field,
    )

    prices = get_price_matrix(
        symbols=symbols,
        start=request.start,
        end=request.end,
        price_field=config.price_field,
    )[symbol]

    if len(prices) > MAX_IMPORTANCE_OBSERVATIONS:
        raise APIError(
            422,
            "workload_limit_exceeded",
            "Feature interpretation exceeds the observation limit.",
        )

    if len(prices) < MIN_IMPORTANCE_OBSERVATIONS:
        raise InsufficientDataError("Feature interpretation requires additional observations.")

    try:
        dataset = build_volatility_dataset(
            prices,
            config,
        )

        split = split_volatility_dataset(dataset)

    except ValueError as exc:
        raise InsufficientDataError(
            "Insufficient eligible observations for model interpretation."
        ) from exc

    training = DatasetPartition(
        X=split.train.X.tail(request.training_window).copy(),
        y=split.train.y.tail(request.training_window).copy(),
        target_end_dates=split.train.target_end_dates.tail(request.training_window).copy(),
    )

    validation = split.validation

    model = fit_volatility_model(
        request.model,
        training,
        config,
    )

    permutation = calculate_permutation_importance(
        model,
        validation.X,
        validation.y,
        repeats=request.repeats,
        random_seed=request.random_seed,
    )

    native = None

    if request.model in {"ridge", "random_forest"}:
        native = [
            NativeImportanceResponse.model_validate(record)
            for record in frame_to_records(calculate_native_importance(model))
        ]

    permutation_records = [
        PermutationImportanceResponse.model_validate(record)
        for record in frame_to_records(permutation)
    ]

    return ImportanceResponse(
        configuration=request.model_copy(update={"symbol": symbol}),
        symbol=symbol,
        model=request.model,
        feature_count=len(model.feature_columns),
        training_start=model.training_start.date(),
        training_end=model.training_end.date(),
        training_target_end=model.training_target_end.date(),
        training_samples=model.training_sample_count,
        validation_start=validation.start_date.date(),
        validation_end=validation.end_date.date(),
        validation_samples=validation.sample_count,
        native_importance_available=native is not None,
        native_importance=native,
        permutation_importance=permutation_records,
        original_validation_rmse=float(permutation["original_rmse"].iloc[0]),
    )
