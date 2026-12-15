import type { AssetAnalytics } from '../../api/types'

import {
    formatPercent,
    formatNumber,
} from '../../lib/format'

import EmptyState from '../../components/feedback/EmptyState'

interface AssetAnalyticsTableProps {
    summary: AssetAnalytics[]
}

function returnTone(value: number | null): string {
    if (value === null || !Number.isFinite(value)) {
        return 'text-qs-muted'
    }

    if (value > 0) return 'text-qs-accent'
    if (value < 0) return 'text-qs-negative'

    return 'text-qs-text'
}

export default function AssetAnalyticsTable({
    summary,
}: AssetAnalyticsTableProps) {
    if (summary.length === 0) {
        return (
            <EmptyState
                title="No analytics available"
                description="Run an analysis to retrieve historical risk and return metrics."
            />
        )
    }

    const headings = [
        'Asset',
        'Total return',
        'Ann. return',
        'Ann. volatility',
        'Sharpe',
        'Sortino',
        'Max drawdown',
    ]

    return (
        <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left text-sm">
                <caption className="sr-only">
                    Historical asset risk and return metrics
                </caption>

                <thead className="bg-qs-raised text-xs text-qs-muted">
                    <tr>
                        {headings.map((heading) => (
                            <th
                                key={heading}
                                scope="col"
                                className="px-3 py-3 font-medium"
                            >
                                {heading}
                            </th>
                        ))}
                    </tr>
                </thead>

                <tbody className="divide-y divide-qs-border">
                    {summary.map((asset) => (
                        <tr
                            key={asset.symbol}
                            className="hover:bg-qs-raised/50"
                        >
                            <th
                                scope="row"
                                className="px-3 py-4 font-semibold text-qs-accent"
                            >
                                {asset.symbol}
                            </th>

                            <td className={`px-3 py-4 tabular-nums ${returnTone(asset.total_return)}`}>
                                {formatPercent(asset.total_return)}
                            </td>

                            <td className={`px-3 py-4 tabular-nums ${returnTone(asset.annualized_return)}`}>
                                {formatPercent(asset.annualized_return)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatPercent(asset.annualized_volatility)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatNumber(asset.sharpe_ratio)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatNumber(asset.sortino_ratio)}
                            </td>

                            <td className="px-3 py-4 tabular-nums text-qs-negative">
                                {formatPercent(asset.max_drawdown)}
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    )
}
