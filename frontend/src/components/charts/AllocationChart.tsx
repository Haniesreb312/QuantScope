import { useMemo } from 'react'
import type { Data, Layout } from 'plotly.js'

import FinancialChart from './FinancialChart'
import EmptyState from '../feedback/EmptyState'

interface AllocationChartProps {
    weights: Record<string, number>
    height?: number
}

const colors = [
    '#38e0b4',
    '#598bfa',
    '#f2c46d',
    '#f16b7b',
    '#a0aec0',
    '#a78bfa',
    '#67e8f9',
    '#fb923c',
    '#ec4899',
    '#84cc16',
    '#818cf8',
    '#f97316',
    '#22d3ee',
    '#c084fc',
    '#eab308',
]

const layout: Partial<Layout> = {
    showlegend: true,

    hovermode: 'closest',

    margin: {
        l: 12,
        r: 12,
        t: 20,
        b: 55,
    },

    legend: {
        orientation: 'h',
        x: 0,
        y: -0.1,
    },

    annotations: [
        {
            text: 'Allocation',
            showarrow: false,
            x: 0.5,
            y: 0.5,
            font: {
                size: 14,
                color: '#f1f5f9',
            },
        },
    ],
}

export default function AllocationChart({
    weights,
    height = 340,
}: AllocationChartProps) {
    const data = useMemo<Data[]>(() => {
        const entries = Object.entries(weights).filter(
            ([, weight]) =>
                Number.isFinite(weight) && weight > 0,
        )

        if (entries.length === 0) {
            return []
        }

        return [
            {
                type: 'pie',
                labels: entries.map(([symbol]) => symbol),
                values: entries.map(([, weight]) => weight),
                hole: 0.65,
                sort: false,

                marker: {
                    colors,
                    line: {
                        color: '#090e17',
                        width: 2,
                    },
                },

                textinfo: 'percent',
                textposition: 'inside',

                hovertemplate:
                    '%{label}: %{percent}<extra></extra>',
            },
        ]
    }, [weights])

    if (data.length === 0) {
        return (
            <EmptyState
                title="No allocation available"
                description="Construct a portfolio to visualize its asset weights."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={height}
            ariaLabel="Portfolio asset allocation donut chart"
        />
    )
}
