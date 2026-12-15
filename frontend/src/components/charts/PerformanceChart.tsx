import { useMemo } from 'react'

import type { Data, Layout } from 'plotly.js'
import type { FinancialMatrix } from '../../api/types'

import {
    matrixToSeries,
    normalizePriceMatrix,
} from '../../lib/matrix'

import FinancialChart from './FinancialChart'
import EmptyState from '../feedback/EmptyState'

interface PerformanceChartProps {
    prices: FinancialMatrix
    height?: number
}

const layout: Partial<Layout> = {
    xaxis: {
        type: 'date',
    },

    yaxis: {
        title: {
            text: 'Normalized price',
        },
    },

    hovermode: 'x unified',

    showlegend: true,

    margin: {
        l: 65,
        r: 24,
        t: 20,
        b: 75,
    },
}

export default function PerformanceChart({
    prices,
    height = 360,
}: PerformanceChartProps) {
    const data = useMemo<Data[]>(() => {
        const normalized = normalizePriceMatrix(prices)

        return matrixToSeries(normalized).map(
            (series) => ({
                type: 'scatter',
                mode: 'lines',

                name: series.name,
                x: series.x,
                y: series.y,

                line: {
                    width: 2,
                },

                connectgaps: false,

                hovertemplate:
                    '%{y:.2f}<extra>%{fullData.name}</extra>',
            }),
        )
    }, [prices])

    if (
        prices.index.length === 0 ||
        prices.columns.length === 0
    ) {
        return (
            <EmptyState
                title="No historical prices"
                description="Select assets and a valid historical date range."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={height}
            ariaLabel="Normalized historical asset performance, starting at 100"
        />
    )
}
