import { useState } from 'react'
import type { FormEvent } from 'react'

import type { AnalyticsRequest } from '../api/types'

import { useAssets } from '../hooks/useApiQueries'
import { useAnalytics } from '../hooks/useAnalytics'

import {
    validateAssetSelection,
    validateDateRange,
} from '../lib/validation'

import {
    formatDate,
    formatInteger,
} from '../lib/format'

import PageHeader from '../components/ui/PageHeader'
import Panel from '../components/ui/Panel'
import MetricCard from '../components/ui/MetricCard'
import AssetSelector from '../components/ui/AssetSelector'
import DateRangeFields from '../components/ui/DateRangeFields'

import LoadingState from '../components/feedback/LoadingState'
import EmptyState from '../components/feedback/EmptyState'
import ErrorState from '../components/feedback/ErrorState'

import PerformanceChart from '../components/charts/PerformanceChart'
import CorrelationHeatmap from '../components/charts/CorrelationHeatmap'

import AssetAnalyticsTable from '../features/market/AssetAnalyticsTable'

type PriceField = AnalyticsRequest['price_field']

export default function MarketExplorerPage() {
    const assetsQuery = useAssets()
    const analytics = useAnalytics()

    const [symbols, setSymbols] = useState<string[]>([
        'SPY',
        'AAPL',
        'GLD',
    ])

    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [priceField, setPriceField] =
        useState<PriceField>('adjusted_close')

    const [validationError, setValidationError] =
        useState<string | null>(null)

    const [correlationMethod, setCorrelationMethod] =
        useState<'pearson' | 'spearman'>('pearson')

    const result = analytics.data
    const pending = analytics.isPending
    const assets = assetsQuery.data?.assets ?? []

    function handleSubmit(event: FormEvent<HTMLFormElement>) {
        event.preventDefault()

        if (pending) return

        const error =
            validateAssetSelection(symbols) ||
            validateDateRange(start, end)

        if (error) {
            setValidationError(error)
            return
        }

        if (
            symbols.some(
                (symbol) =>
                    !assets.some((asset) => asset.symbol === symbol),
            )
        ) {
            setValidationError(
                'Select instruments available in the historical dataset.',
            )
            return
        }

        setValidationError(null)

        const request: AnalyticsRequest = {
            symbols,
            start,
            end,
            price_field: priceField,
            periods_per_year: 252,
            annual_risk_free_rate: 0,
            confidence_level: 0.95,
            initial_investment: 10_000,
        }

        analytics.mutate(request)
    }

    return (
        <>
            <PageHeader
                title="Market explorer"
                description="Explore historical prices, compare asset performance and quantify financial risk."
            />

            <Panel
                title="Research controls"
                description="Select instruments and historical analysis parameters."
            >
                {assetsQuery.isPending ? (
                    <LoadingState message="Loading available instruments..." />
                ) : assetsQuery.isError ? (
                    <ErrorState
                        error={assetsQuery.error}
                        onRetry={() => {
                            void assetsQuery.refetch()
                        }}
                    />
                ) : (
                    <form onSubmit={handleSubmit}>
                        <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
                            <AssetSelector
                                assets={assets}
                                selected={symbols}
                                onChange={setSymbols}
                                disabled={pending}
                            />

                            <div className="min-w-0 space-y-4">
                                <DateRangeFields
                                    start={start}
                                    end={end}
                                    onStartChange={setStart}
                                    onEndChange={setEnd}
                                    disabled={pending}
                                />

                                <div>
                                    <label
                                        htmlFor="market-price-field"
                                        className="text-xs font-medium text-qs-muted"
                                    >
                                        Price field
                                    </label>

                                    <select
                                        id="market-price-field"
                                        value={priceField}
                                        disabled={pending}
                                        onChange={(event) =>
                                            setPriceField(
                                                event.target.value as PriceField,
                                            )
                                        }
                                        className="mt-2 w-full rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text"
                                    >
                                        <option value="adjusted_close">
                                            Adjusted close
                                        </option>

                                        <option value="close">
                                            Raw close
                                        </option>
                                    </select>
                                </div>

                                <p className="text-xs leading-relaxed text-qs-muted">
                                    Annualization: 252 periods · Risk-free rate:
                                    0% · Historical research only
                                </p>

                                <button
                                    type="submit"
                                    disabled={pending || assets.length === 0}
                                    className="w-full rounded-qs-sm bg-qs-accent px-5 py-3 text-sm font-semibold text-qs-background hover:brightness-110 disabled:opacity-50 sm:w-auto"
                                >
                                    {pending
                                        ? 'Calculating...'
                                        : 'Run analysis'}
                                </button>
                            </div>
                        </div>

                        {validationError && (
                            <p
                                role="alert"
                                className="mt-4 text-sm text-qs-warning"
                            >
                                {validationError}
                            </p>
                        )}
                    </form>
                )}
            </Panel>

            <div className="mt-5">
                {pending ? (
                    <LoadingState message="Calculating historical financial analytics..." />
                ) : analytics.isError ? (
                    <ErrorState error={analytics.error} />
                ) : !result ? (
                    <Panel title="Historical analysis">
                        <EmptyState
                            title="Ready for research"
                            description="Choose your assets and dates, then run an analysis to retrieve actual historical financial results."
                        />
                    </Panel>
                ) : (
                    <>
                        <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised px-4 py-3 text-xs text-qs-muted">
                            Results for {result.symbols.join(', ')}
                            {' · '}
                            {formatDate(result.first_observation)}
                            {' – '}
                            {formatDate(result.last_observation)}
                            {' · '}
                            {result.price_field === 'adjusted_close'
                                ? 'Adjusted close'
                                : 'Raw close'}
                        </div>

                        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                            <MetricCard
                                label="Analyzed assets"
                                value={formatInteger(result.asset_count)}
                                context="Historical instruments"
                                tone="positive"
                            />

                            <MetricCard
                                label="Price observations"
                                value={formatInteger(result.price_observations)}
                                context="Aligned historical sample"
                            />

                            <MetricCard
                                label="Return observations"
                                value={formatInteger(result.return_observations)}
                                context="Historical return sample"
                            />

                            <MetricCard
                                label="Confidence level"
                                value={`${(result.confidence_level * 100).toFixed(0)}%`}
                                context="Risk estimation"
                            />
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Normalized historical performance"
                                description="All selected assets rebased to 100 at the first observation."
                            >
                                <PerformanceChart
                                    prices={result.prices}
                                    height={380}
                                />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Risk and return summary"
                                description="Historical financial metrics computed by the QuantScope analytics engine."
                            >
                                <AssetAnalyticsTable
                                    summary={result.summary}
                                />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Return correlation"
                                description="Pairwise historical return relationships."
                            >
                                <div className="mb-4 flex flex-wrap gap-2">
                                    {(['pearson', 'spearman'] as const).map(
                                        (method) => (
                                            <button
                                                key={method}
                                                type="button"
                                                aria-pressed={correlationMethod === method}
                                                onClick={() =>
                                                    setCorrelationMethod(method)
                                                }
                                                className={`rounded-qs-sm border px-4 py-2 text-xs capitalize ${correlationMethod === method
                                                        ? 'border-qs-accent bg-qs-accent/10 text-qs-accent'
                                                        : 'border-qs-border bg-qs-background text-qs-muted'
                                                    }`}
                                            >
                                                {method}
                                            </button>
                                        ),
                                    )}
                                </div>

                                <CorrelationHeatmap
                                    matrix={
                                        correlationMethod === 'pearson'
                                            ? result.pearson_correlation
                                            : result.spearman_correlation
                                    }
                                />
                            </Panel>
                        </div>

                        <p className="mt-5 text-xs leading-relaxed text-qs-muted">
                            Historical performance does not guarantee future
                            results. Correlation is not evidence of causation.
                        </p>
                    </>
                )}
            </div>
        </>
    )
}
