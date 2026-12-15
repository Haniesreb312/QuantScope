import { useState } from 'react'

import { useAssets } from '../hooks/useApiQueries'

import PageHeader from '../components/ui/PageHeader'
import LoadingState from '../components/feedback/LoadingState'
import ErrorState from '../components/feedback/ErrorState'

import ForecastWorkspace from '../features/ml/ForecastWorkspace'
import ResearchWorkspace from '../features/ml/ResearchWorkspace'
import ImportanceWorkspace from '../features/ml/ImportanceWorkspace'

const workspaces = [
    {
        id: 'forecast',
        label: 'Volatility forecasting',
    },
    {
        id: 'research',
        label: 'Model research',
    },
    {
        id: 'importance',
        label: 'Feature importance',
    },
] as const

type Workspace = typeof workspaces[number]['id']

export default function MLLaboratoryPage() {
    const assetsQuery = useAssets()

    const [workspace, setWorkspace] =
        useState<Workspace>('forecast')

    const assets = assetsQuery.data?.assets ?? []

    return (
        <>
            <PageHeader
                title="ML laboratory"
                description="Investigate volatility forecasting, chronological model evaluation and financial feature importance."
            />

            <div className="mb-5 rounded-qs-md border border-qs-warning/30 bg-qs-warning/5 p-4 text-xs leading-relaxed text-qs-warning">
                Historical machine learning research only.
                No live forecasts or investment recommendations.
            </div>

            <div
                role="group"
                aria-label="Machine learning workspaces"
                className="mb-5 flex flex-wrap gap-2"
            >
                {workspaces.map((item) => (
                    <button
                        key={item.id}
                        type="button"
                        aria-pressed={workspace === item.id}
                        onClick={() => setWorkspace(item.id)}
                        className={`rounded-qs-sm border px-4 py-3 text-sm font-medium ${workspace === item.id
                                ? 'border-qs-accent bg-qs-accent/10 text-qs-accent'
                                : 'border-qs-border bg-qs-surface text-qs-muted'
                            }`}
                    >
                        {item.label}
                    </button>
                ))}
            </div>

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
                <>
                    {workspace === 'forecast' && (
                        <ForecastWorkspace assets={assets} />
                    )}

                    {workspace === 'research' && (
                        <ResearchWorkspace assets={assets} />
                    )}

                    {workspace === 'importance' && (
                        <ImportanceWorkspace assets={assets} />
                    )}
                </>
            )}
        </>
    )
}
