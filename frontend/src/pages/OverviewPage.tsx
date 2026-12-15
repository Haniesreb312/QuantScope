import { Link } from 'react-router-dom'

import { navigation } from '../app/navigation'
import { useAssets } from '../hooks/useApiQueries'
import { formatInteger, formatDate } from '../lib/format'

import PageHeader from '../components/ui/PageHeader'
import Panel from '../components/ui/Panel'
import MetricCard from '../components/ui/MetricCard'
import ConnectionStatus from '../components/ui/ConnectionStatus'

import LoadingState from '../components/feedback/LoadingState'
import ErrorState from '../components/feedback/ErrorState'
import EmptyState from '../components/feedback/EmptyState'

export default function OverviewPage() {
    const assetsQuery = useAssets()

    const assets = assetsQuery.data?.assets ?? []

    const totalObservations = assetsQuery.data
        ? assets.reduce(
            (total, asset) => total + asset.observation_count,
            0,
        )
        : undefined

    const firstDates = assets
        .map((asset) => asset.first_date)
        .filter((date): date is string => date !== null)
        .sort()

    const lastDates = assets
        .map((asset) => asset.last_date)
        .filter((date): date is string => date !== null)
        .sort()

    const firstDate = firstDates[0]
    const lastDate = lastDates.at(-1)

    const coverage =
        firstDate && lastDate
            ? `${formatDate(firstDate)} – ${formatDate(lastDate)}`
            : 'Historical dataset'

    return (
        <>
            <PageHeader
                title="Research overview"
                description="Explore historical markets, construct portfolios and evaluate financial models."
            />

            <div className="mb-5">
                <ConnectionStatus />
            </div>

            <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-surface px-4 py-3 text-xs text-qs-muted">
                Historical research only · No live market feed
                {firstDate && lastDate && ` · ${coverage}`}
            </div>

            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                <MetricCard
                    label="Available assets"
                    value={formatInteger(assetsQuery.data?.count)}
                    context={
                        assetsQuery.data
                            ? 'Historical instruments'
                            : 'Awaiting asset data'
                    }
                    tone={assetsQuery.data ? 'positive' : 'neutral'}
                />

                <MetricCard
                    label="Daily price records"
                    value={formatInteger(totalObservations)}
                    context="Historical observations"
                    tone={assetsQuery.data ? 'positive' : 'neutral'}
                />

                <MetricCard
                    label="Forecast models"
                    value={6}
                    context="Statistical and ML"
                    tone="positive"
                />

                <MetricCard
                    label="Research modules"
                    value={5}
                    context="Financial research tools"
                    tone="positive"
                />
            </div>

            <div className="mt-5 grid gap-4 xl:grid-cols-[minmax(0,1.7fr)_minmax(0,1fr)]">
                <Panel
                    title="Historical performance"
                    description="Compare normalized historical asset prices."
                >
                    <div className="flex min-h-[260px] flex-col items-center justify-center rounded-qs-md bg-qs-background p-6 text-center">
                        <p className="text-sm font-medium">
                            No analysis loaded
                        </p>

                        <p className="mt-2 text-xs text-qs-muted">
                            Open the market explorer to begin your research.
                        </p>

                        <Link
                            to="/market"
                            className="mt-5 rounded-qs-sm bg-qs-accent px-4 py-2 text-sm font-medium text-qs-background"
                        >
                            Explore markets
                        </Link>
                    </div>
                </Panel>

                <Panel
                    title="Asset universe"
                    description="Available historical instruments"
                >
                    {assetsQuery.isPending ? (
                        <LoadingState message="Retrieving asset metadata..." />
                    ) : assetsQuery.isError ? (
                        <ErrorState
                            error={assetsQuery.error}
                            onRetry={() => {
                                void assetsQuery.refetch()
                            }}
                        />
                    ) : assets.length === 0 ? (
                        <EmptyState
                            title="No assets available"
                            description="The historical database contains no supported instruments."
                        />
                    ) : (
                        <div className="max-h-[260px] space-y-2 overflow-y-auto pr-1">
                            {assets.map((asset) => (
                                <div
                                    key={asset.symbol}
                                    className="flex items-center justify-between gap-3 rounded-qs-md bg-qs-background px-3 py-3"
                                >
                                    <div className="min-w-0">
                                        <p className="text-sm font-semibold text-qs-accent">
                                            {asset.symbol}
                                        </p>

                                        <p className="mt-1 truncate text-xs text-qs-muted">
                                            {asset.name}
                                        </p>
                                    </div>

                                    <div className="shrink-0 text-right">
                                        <p className="text-xs text-qs-text">
                                            {asset.currency}
                                        </p>

                                        <p className="mt-1 text-xs text-qs-muted">
                                            {formatInteger(asset.observation_count)} records
                                        </p>
                                    </div>
                                </div>
                            ))}
                        </div>
                    )}
                </Panel>
            </div>

            <section className="mt-6">
                <h2 className="mb-4 text-lg font-semibold">
                    Research modules
                </h2>

                <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                    {navigation.slice(1).map((item) => (
                        <Link
                            key={item.path}
                            to={item.path}
                            className="rounded-qs-lg border border-qs-border bg-qs-surface p-5 transition-colors hover:border-qs-accent"
                        >
                            <h3 className="font-medium text-qs-text">
                                {item.label}
                            </h3>

                            <p className="mt-2 text-sm text-qs-muted">
                                {item.description}
                            </p>

                            <p className="mt-4 text-xs text-qs-accent">
                                Open workspace →
                            </p>
                        </Link>
                    ))}
                </div>
            </section>
        </>
    )
}
