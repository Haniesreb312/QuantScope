"""Application-facing financial analytics service."""

from quantscope.analytics.service import (
    AnalyticsConfig,
    analyze_market,
)
from quantscope.api.config import APISettings
from quantscope.api.dependencies import validate_market_request
from quantscope.api.schemas.analytics import (
    AnalyticsRequest,
    AnalyticsResponse,
    AssetAnalyticsResponse,
    FinancialMatrix,
)
from quantscope.api.serialization import (
    frame_to_matrix,
    frame_to_records,
)


def execute_analytics(
    request: AnalyticsRequest,
    settings: APISettings,
) -> AnalyticsResponse:
    """Execute historical analytics and serialize the result."""

    symbols = validate_market_request(
        request.symbols,
        request.start,
        request.end,
        settings,
    )

    config = AnalyticsConfig(
        periods_per_year=request.periods_per_year,
        annual_risk_free_rate=request.annual_risk_free_rate,
        confidence_level=request.confidence_level,
        initial_investment=request.initial_investment,
        price_field=request.price_field,
    )

    result = analyze_market(
        symbols=symbols,
        start=request.start,
        end=request.end,
        config=config,
    )

    summary = [
        AssetAnalyticsResponse.model_validate(record)
        for record in frame_to_records(result.summary.reset_index())
    ]

    return AnalyticsResponse(
        symbols=symbols,
        start=request.start,
        end=request.end,
        first_observation=result.prices.index[0].date(),
        last_observation=result.prices.index[-1].date(),
        price_field=config.price_field,
        periods_per_year=config.periods_per_year,
        annual_risk_free_rate=config.annual_risk_free_rate,
        confidence_level=config.confidence_level,
        initial_investment=config.initial_investment,
        asset_count=result.asset_count,
        price_observations=result.price_observations,
        return_observations=result.return_observations,
        summary=summary,
        prices=FinancialMatrix.model_validate(frame_to_matrix(result.prices)),
        simple_returns=FinancialMatrix.model_validate(frame_to_matrix(result.simple_returns)),
        log_returns=FinancialMatrix.model_validate(frame_to_matrix(result.log_returns)),
        cumulative_returns=FinancialMatrix.model_validate(
            frame_to_matrix(result.cumulative_returns)
        ),
        wealth_index=FinancialMatrix.model_validate(frame_to_matrix(result.wealth_index)),
        drawdowns=FinancialMatrix.model_validate(frame_to_matrix(result.drawdowns)),
        covariance=FinancialMatrix.model_validate(frame_to_matrix(result.covariance)),
        annualized_covariance=FinancialMatrix.model_validate(
            frame_to_matrix(result.annualized_covariance)
        ),
        pearson_correlation=FinancialMatrix.model_validate(
            frame_to_matrix(result.pearson_correlation)
        ),
        spearman_correlation=FinancialMatrix.model_validate(
            frame_to_matrix(result.spearman_correlation)
        ),
    )
