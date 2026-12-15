import {
    useHealth,
    useReadiness,
} from '../../hooks/useApiQueries'

export default function ConnectionStatus() {
    const health = useHealth()
    const readiness = useReadiness()

    const connected =
        health.data?.status === 'ok' &&
        readiness.data?.status === 'ready' &&
        readiness.data?.database === 'connected' &&
        !health.isError &&
        !readiness.isError

    const checking =
        health.isFetching || readiness.isFetching

    const offline = health.isError

    const label = checking
        ? 'Checking services'
        : connected
            ? 'API and database connected'
            : offline
                ? 'API unavailable'
                : 'Database unavailable'

    const tone = checking
        ? 'text-qs-info'
        : connected
            ? 'text-qs-accent'
            : 'text-qs-warning'

    const dot = checking
        ? 'bg-qs-info animate-pulse'
        : connected
            ? 'bg-qs-accent'
            : 'bg-qs-warning'

    return (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-qs-md border border-qs-border bg-qs-raised px-4 py-3">
            <div
                role="status"
                className={`flex items-center gap-2 text-xs ${tone}`}
            >
                <span
                    aria-hidden="true"
                    className={`h-2 w-2 rounded-full ${dot}`}
                />

                {label}
            </div>

            <button
                type="button"
                disabled={checking}
                onClick={() => {
                    void health.refetch()
                    void readiness.refetch()
                }}
                className="text-xs text-qs-muted hover:text-qs-accent disabled:opacity-50"
            >
                Refresh status
            </button>
        </div>
    )
}
