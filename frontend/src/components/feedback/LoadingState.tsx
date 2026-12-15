interface LoadingStateProps {
    message?: string
}

export default function LoadingState({
    message = 'Loading historical data...',
}: LoadingStateProps) {
    return (
        <div
            role="status"
            className="flex min-h-[140px] flex-col items-center justify-center gap-3 rounded-qs-md bg-qs-background p-6"
        >
            <div
                aria-hidden="true"
                className="h-7 w-7 animate-spin rounded-full border-2 border-qs-border border-t-qs-accent"
            />

            <p className="text-sm text-qs-muted">
                {message}
            </p>
        </div>
    )
}
