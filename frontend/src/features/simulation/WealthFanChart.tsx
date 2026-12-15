import { useMemo } from 'react'
import type { Data, Layout } from 'plotly.js'
import type { SimulationResponse } from '../../api/types'

import FinancialChart from '../../components/charts/FinancialChart'
import EmptyState from '../../components/feedback/EmptyState'

interface WealthFanChartProps {
    result: SimulationResponse
}

export default function WealthFanChart({
    result,
}: WealthFanChartProps) {
    const data = useMemo<Data[]>(() => {
        const matrix = result.wealth_percentiles

        const x = matrix.index.map(Number)

        const required = [5, 25, 50, 75, 95]

        const columns = required.map((percentile) =>
            matrix.columns.findIndex(
                (column) => Number(column) === percentile,
            ),
        )

        if (
            x.length === 0 ||
            x.some((value) => !Number.isFinite(value)) ||
            columns.some((index) => index < 0)
        ) {
            return []
        }

        function percentile(value: number) {
            const column = matrix.columns.findIndex(
                (name) => Number(name) === value,
            )

            return matrix.values.map(
                (row) => row[column] ?? null,
            )
        }

        return [
            {
                type: 'scatter',
                mode: 'lines',
                name: '5th percentile',
                x,
                y: percentile(5),
                line: { color: '#598bfa', width: 0.5 },
                showlegend: false,
                hoverinfo: 'skip',
            },
            {
                type: 'scatter',
                mode: 'lines',
                name: '5th–95th percentile',
                x,
                y: percentile(95),
                fill: 'tonexty',
                fillcolor: 'rgba(89,139,250,0.18)',
                line: { color: '#598bfa', width: 0.5 },
                hovertemplate:
                    '95th: $%{y:,.2f}<extra></extra>',
            },
            {
                type: 'scatter',
                mode: 'lines',
                name: '25th percentile',
                x,
                y: percentile(25),
                line: { color: '#38e0b4', width: 0.5 },
                showlegend: false,
                hoverinfo: 'skip',
            },
            {
                type: 'scatter',
                mode: 'lines',
                name: '25th–75th percentile',
                x,
                y: percentile(75),
                fill: 'tonexty',
                fillcolor: 'rgba(56,224,180,0.22)',
                line: { color: '#38e0b4', width: 0.5 },
                hovertemplate:
                    '75th: $%{y:,.2f}<extra></extra>',
            },
            {
                type: 'scatter',
                mode: 'lines',
                name: 'Median wealth',
                x,
                y: percentile(50),
                line: { color: '#38e0b4', width: 2.5 },
                hovertemplate:
                    'Median: $%{y:,.2f}<extra></extra>',
            },
            {
                type: 'scatter',
                mode: 'lines',
                name: 'Mean wealth',
                x,
                y: result.mean_wealth_path,
                line: {
                    color: '#598bfa',
                    width: 1.5,
                    dash: 'dash',
                },
                hovertemplate:
                    'Mean: $%{y:,.2f}<extra></extra>',
            },
        ]
    }, [result])

    const layout = useMemo<Partial<Layout>>(
        () => ({
            xaxis: {
                title: { text: 'Trading periods' },
                type: 'linear',
            },

            yaxis: {
                title: { text: 'Portfolio wealth (USD)' },
                tickprefix: '$',
                tickformat: ',.0f',
            },

            hovermode: 'x unified',
            showlegend: true,

            margin: {
                l: 85,
                r: 20,
                t: 20,
                b: 85,
            },

            shapes: [
                {
                    type: 'line',
                    xref: 'paper',
                    yref: 'y',
                    x0: 0,
                    x1: 1,
                    y0: result.initial_capital,
                    y1: result.initial_capital,
                    line: {
                        color: '#f2c46d',
                        width: 1,
                        dash: 'dash',
                    },
                },
            ],
        }),
        [result.initial_capital],
    )

    if (data.length === 0) {
        return (
            <EmptyState
                title="No wealth projections available"
                description="A valid simulation percentile matrix is required."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={350}
            ariaLabel="Simulated portfolio wealth with median, mean and percentile bands"
        />
    )
}
