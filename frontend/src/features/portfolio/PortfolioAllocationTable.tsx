import type { PortfolioResponse } from '../../api/types'

import {
    formatCurrency,
    formatPercent,
} from '../../lib/format'

interface PortfolioAllocationTableProps {
    assets: PortfolioResponse['asset_summary']
}

export default function PortfolioAllocationTable({
    assets,
}: PortfolioAllocationTableProps) {
    const headings = [
        'Asset',
        'Weight',
        'Capital allocation',
        'Expected return',
        'Asset volatility',
        'Risk contribution',
    ]

    return (
        <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left text-sm">
                <caption className="sr-only">
                    Portfolio allocation and percentage risk contributions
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
                    {assets.map((asset) => (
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

                            <td className="px-3 py-4 tabular-nums">
                                {formatPercent(asset.weight)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatCurrency(asset.capital_allocation)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatPercent(asset.expected_return)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatPercent(asset.asset_volatility)}
                            </td>

                            <td className="px-3 py-4 tabular-nums">
                                {formatPercent(
                                    asset.percentage_risk_contribution,
                                )}
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    )
}
