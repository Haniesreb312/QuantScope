interface EmptyStateProps {
    title: string
    description: string
}

export default function EmptyState({
    title,
    description,
}: EmptyStateProps) {
    return (
        <div className="flex min-h-[140px] flex-col items-center justify-center rounded-qs-md bg-qs-background p-6 text-center">
            <p className="text-sm font-medium text-qs-text">
                {title}
            </p>

            <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                {description}
            </p>
        </div>
    )
}
