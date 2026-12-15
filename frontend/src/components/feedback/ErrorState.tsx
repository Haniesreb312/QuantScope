import { ApiError, getErrorMessage } from '../../api/errors'

interface ErrorStateProps {
    error: unknown
    onRetry?: () => void
}

export default function ErrorState({
    error,
    onRetry,
}: ErrorStateProps) {
    return (
        <div
            role="alert"
            className="rounded-qs-md border border-qs-negative/30 bg-qs-negative/5 p-4"
        >
            <h3 className="text-sm font-semibold text-qs-negative">
                Unable to complete request
            </h3>

            <p className="mt-2 text-sm text-qs-muted">
                {getErrorMessage(error)}
            </p>

            {error instanceof ApiError &&
                error.details.length > 0 && (
                    <ul className="mt-3 space-y-1 text-xs text-qs-muted">
                        {error.details.map((detail, index) => (
                            <li key={index}>
                                {detail.location.join('.')}
                                {detail.location.length > 0 ? ': ' : ''}
                                {detail.message}
                            </li>
                        ))}
                    </ul>
                )}

            {onRetry && (
                <button
                    type="button"
                    onClick={onRetry}
                    className="mt-4 rounded-qs-sm border border-qs-border bg-qs-raised px-4 py-2 text-sm text-qs-text hover:border-qs-accent"
                >
                    Retry request
                </button>
            )}
        </div>
    )
}
