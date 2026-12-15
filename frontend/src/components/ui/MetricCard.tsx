interface MetricCardProps {
    label: string
    value: string | number
    context?: string
    tone?: 'neutral' | 'positive' | 'negative' | 'warning'
}

const toneClasses = {
    neutral: 'text-qs-muted',
    positive: 'text-qs-accent',
    negative: 'text-qs-negative',
    warning: 'text-qs-warning',
} as const

export default function MetricCard({
    label,
    value,
    context,
    tone = 'neutral',
}: MetricCardProps) {
    return (
        <article className="min-w-0 rounded-qs-lg border border-qs-border bg-qs-surface p-4 sm:p-5">
            <p className="text-xs font-medium text-qs-muted">
                {label}
            </p>

            <p className="mt-3 break-words text-2xl font-semibold tabular-nums text-qs-text">
                {value}
            </p>

            {context && (
                <p className={`mt-2 text-xs ${toneClasses[tone]}`}>
                    {context}
                </p>
            )}
        </article>
    )
}
