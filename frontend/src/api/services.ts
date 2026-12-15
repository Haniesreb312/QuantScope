import { apiRequest } from './client'

import type {
    HealthResponse,
    ReadinessResponse,
    Asset,
    AssetListResponse,
    HistoricalPricesQuery,
    HistoricalPricesResponse,
    AnalyticsRequest,
    AnalyticsResponse,
    PortfolioRequest,
    PortfolioResponse,
    SimulationRequest,
    SimulationResponse,
    BacktestRequest,
    BacktestResponse,
    ForecastRequest,
    ForecastResponse,
    ResearchRequest,
    ResearchResponse,
    ImportanceRequest,
    ImportanceResponse,
} from './types'

export const api = {
    health(signal?: AbortSignal) {
        return apiRequest<HealthResponse>('/health', {
            signal,
        })
    },

    readiness(signal?: AbortSignal) {
        return apiRequest<ReadinessResponse>('/ready', {
            signal,
        })
    },

    assets(signal?: AbortSignal) {
        return apiRequest<AssetListResponse>(
            '/api/v1/assets',
            { signal },
        )
    },

    asset(symbol: string, signal?: AbortSignal) {
        return apiRequest<Asset>(
            `/api/v1/assets/${encodeURIComponent(symbol)}`,
            { signal },
        )
    },

    historicalPrices(
        query: HistoricalPricesQuery,
        signal?: AbortSignal,
    ) {
        return apiRequest<HistoricalPricesResponse>(
            '/api/v1/market/prices',
            {
                query: { ...query },
                signal,
            },
        )
    },

    analytics(
        body: AnalyticsRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<AnalyticsResponse>(
            '/api/v1/analytics',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },

    optimizePortfolio(
        body: PortfolioRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<PortfolioResponse>(
            '/api/v1/portfolio/optimize',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },

    simulation(
        body: SimulationRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<SimulationResponse>(
            '/api/v1/simulation',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },

    backtest(
        body: BacktestRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<BacktestResponse>(
            '/api/v1/backtesting',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },

    forecast(
        body: ForecastRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<ForecastResponse>(
            '/api/v1/ml/forecast',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },

    research(
        body: ResearchRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<ResearchResponse>(
            '/api/v1/ml/research',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },

    importance(
        body: ImportanceRequest,
        signal?: AbortSignal,
    ) {
        return apiRequest<ImportanceResponse>(
            '/api/v1/ml/importance',
            {
                method: 'POST',
                body,
                signal,
            },
        )
    },
}
