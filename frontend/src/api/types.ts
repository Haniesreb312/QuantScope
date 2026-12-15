import type { components, paths } from './generated'

export type HealthResponse =
    components['schemas']['HealthResponse']

export type ReadinessResponse =
    components['schemas']['ReadinessResponse']

export type Asset =
    components['schemas']['AssetResponse']

export type AssetListResponse =
    components['schemas']['AssetListResponse']

export type DailyPrice =
    components['schemas']['DailyPriceResponse']

export type HistoricalPricesResponse =
    components['schemas']['HistoricalPricesResponse']

export type HistoricalPricesQuery = NonNullable<
    paths['/api/v1/market/prices']['get']['parameters']['query']
>

export type FinancialMatrix =
    components['schemas']['FinancialMatrix']

export type AnalyticsRequest =
    components['schemas']['AnalyticsRequest']

export type AnalyticsResponse =
    components['schemas']['AnalyticsResponse']

export type AssetAnalytics =
    components['schemas']['AssetAnalyticsResponse']

export type PortfolioRequest =
    components['schemas']['PortfolioRequest']

export type PortfolioResponse =
    components['schemas']['PortfolioResponse']

export type SimulationRequest =
    components['schemas']['SimulationRequest']

export type SimulationResponse =
    components['schemas']['SimulationResponse']

export type BacktestRequest =
    components['schemas']['BacktestRequest']

export type BacktestResponse =
    components['schemas']['BacktestResponse']

export type ForecastRequest =
    components['schemas']['ForecastRequest']

export type ForecastResponse =
    components['schemas']['ForecastResponse']

export type ResearchRequest =
    components['schemas']['ResearchRequest']

export type ResearchResponse =
    components['schemas']['ResearchResponse']

export type ImportanceRequest =
    components['schemas']['ImportanceRequest']

export type ImportanceResponse =
    components['schemas']['ImportanceResponse']
