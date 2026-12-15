import type { ReactNode } from 'react'

interface PanelProps {
    title?: string
    description?: string
    children: ReactNode
    className?: string
}

export default function Panel({
    title,
    description,
    children,
    className = '',
}: PanelProps) {
    return (
        <section
            className={`min-w-0 rounded-qs-lg border border-qs-border bg-qs-surface p-4 sm:p-5 ${className}`}
        >
            {title && (
                <h2 className="text-lg font-semibold text-qs-text">
                    {title}
                </h2>
            )}

            {description && (
                <p className="mt-1 text-xs leading-relaxed text-qs-muted">
                    {description}
                </p>
            )}

            <div className={title || description ? 'mt-4' : ''}>
                {children}
            </div>
        </section>
    )
}
