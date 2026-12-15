import { useMemo } from 'react'

import type { Data, Layout } from 'plotly.js'
import type { FinancialMatrix } from '../../api/types'

import { matrixToSeries } from '../../lib/matrix'

import FinancialChart from '../../components/charts/FinancialChart'
import EmptyState from '../../components/feedback/EmptyState'

interface AllocationHistoryChartProps {
    weights: FinancialMatrix
    title?: string
}

const layout: Partial<Layout> = {
    xaxis: {
        type: 'date',
    },

    yaxis: {
        title: {
            text: 'Portfolio weight',
        },

        tickformat: '.0%',
        range: [0, 1],
    },

    hovermode: 'x unified',
    showlegend: true,

    margin: {
        l: 75,
        r: 24,
        t: 20,
        b: 80,
    },
}

export default function AllocationHistoryChart({
    weights,
    title = 'Historical portfolio allocation',
}: AllocationHistoryChartProps) {
    const data = useMemo<Data[]>(() => {
        return matrixToSeries(weights).map((series) => ({
            type: 'scatter',
            mode: 'lines',

            name: series.name,
            x: series.x,
            y: series.y,

            stackgroup: 'allocation',

            line: {
                width: 0.8,
            },

            connectgaps: false,

            hovertemplate:
                '%{y:.2%}<extra>%{fullData.name}</extra>',
        }))
    }, [weights])

    if (
        weights.index.length === 0 ||
        data.length === 0
    ) {
        return (
            <EmptyState
                title="No historical allocations"
                description="Enable detailed backtesting results to inspect portfolio weights."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={350}
            ariaLabel={title}
        />
    )
}
