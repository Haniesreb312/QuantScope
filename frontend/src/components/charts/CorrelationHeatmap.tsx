import type { FinancialMatrix } from '../../api/types'
import { formatNumber } from '../../lib/format'
import EmptyState from '../feedback/EmptyState'

interface CorrelationHeatmapProps {
    matrix: FinancialMatrix
}

function cellColor(value: number | null): string {
    if (value === null || !Number.isFinite(value)) {
        return '#192536'
    }

    const intensity =
        0.08 + Math.min(Math.abs(value), 1) * 0.55

    return value >= 0
        ? `rgba(56, 224, 180, ${intensity})`
        : `rgba(241, 107, 123, ${intensity})`
}

export default function CorrelationHeatmap({
    matrix,
}: CorrelationHeatmapProps) {
    if (
        matrix.index.length === 0 ||
        matrix.columns.length === 0
    ) {
        return (
            <EmptyState
                title="No correlation data"
                description="Select historical assets and run an analysis."
            />
        )
    }

    return (
        <div>
            <div className="overflow-x-auto">
                <table className="w-full border-separate border-spacing-1 text-center text-xs">
                    <caption className="sr-only">
                        Pairwise historical return correlations
                    </caption>

                    <thead>
                        <tr>
                            <th aria-label="Asset" />

                            {matrix.columns.map((column) => (
                                <th
                                    key={column}
                                    scope="col"
                                    className="min-w-14 px-2 py-3 font-medium text-qs-muted"
                                >
                                    {column}
                                </th>
                            ))}
                        </tr>
                    </thead>

                    <tbody>
                        {matrix.index.map((row, rowIndex) => (
                            <tr key={row}>
                                <th
                                    scope="row"
                                    className="px-2 py-2 font-medium text-qs-muted"
                                >
                                    {row}
                                </th>

                                {matrix.columns.map((column, columnIndex) => {
                                    const value =
                                        matrix.values[rowIndex]?.[columnIndex] ??
                                        null

                                    return (
                                        <td
                                            key={column}
                                            title={`${row} / ${column}: ${formatNumber(value, 4)}`}
                                            className="min-w-14 rounded-qs-sm px-2 py-3 font-medium tabular-nums text-qs-text"
                                            style={{
                                                backgroundColor: cellColor(value),
                                            }}
                                        >
                                            {formatNumber(value)}
                                        </td>
                                    )
                                })}
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            <div className="mt-4 flex items-center gap-3 text-xs text-qs-muted">
                <span>-1</span>

                <div
                    aria-hidden="true"
                    className="h-2 flex-1 rounded-full"
                    style={{
                        background:
                            'linear-gradient(to right, #f16b7b, #293649, #38e0b4)',
                    }}
                />

                <span>+1</span>
            </div>

            <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                Negative values indicate inverse linear relationships;
                positive values indicate similar linear movements.
            </p>
        </div>
    )
}
