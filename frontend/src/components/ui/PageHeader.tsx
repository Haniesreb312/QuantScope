interface PageHeaderProps {
    title: string
    description: string
}

export default function PageHeader({
    title,
    description,
}: PageHeaderProps) {
    return (
        <header className="mb-6">
            <h1 className="text-2xl font-semibold tracking-tight text-qs-text sm:text-[32px]">
                {title}
            </h1>

            <p className="mt-2 text-sm leading-relaxed text-qs-muted">
                {description}
            </p>
        </header>
    )
}
