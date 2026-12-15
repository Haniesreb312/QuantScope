import PageHeader from '../components/ui/PageHeader'
import Panel from '../components/ui/Panel'

interface ModulePlaceholderProps {
    title: string
    description: string
}

export default function ModulePlaceholder({
    title,
    description,
}: ModulePlaceholderProps) {
    return (
        <>
            <PageHeader
                title={title}
                description={description}
            />

            <Panel title="Research workspace">
                <p className="text-sm text-qs-muted">
                    This module is being connected to the QuantScope API.
                    Historical analysis results will appear here once
                    the integration is complete.
                </p>
            </Panel>
        </>
    )
}
