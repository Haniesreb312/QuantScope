import { useMemo } from 'react'
import type { Data, Layout } from 'plotly.js'
import type { FinancialMatrix } from '../../api/types'

import { getMatrixColumn } from '../../lib/matrix'

import FinancialChart from '../../components/charts/FinancialChart'
import EmptyState from '../../components/feedback/EmptyState'

interface SeriesConfig {
    column: string
    label: string
    color: string
    type?: 'line' | 'bar'
    fill?: boolean
}

interface BacktestSeriesChartProps {
    matrix: FinancialMatrix
    series: SeriesConfig[]
    unit: 'currency' | 'percent' | 'number'
    axisTitle: string
    ariaLabel: string
    height?: number
}

export default function BacktestSeriesChart({
    matrix,
    series,
    unit,
    axisTitle,
    ariaLabel,
    height = 350,
}: BacktestSeriesChartProps) {
    const data = useMemo<Data[]>(() => {
        const traces: Data[] = []

        for (const item of series) {
            const values = getMatrixColumn(
                matrix,
                item.column,
            )

            if (
                !values ||
                !values.some((value) => value !== null)
            ) {
                continue
            }

            const hovertemplate =
                unit === 'currency'
                    ? '$%{y:,.2f}<extra>%{fullData.name}</extra>'
                    : unit === 'percent'
                        ? '%{y:.2%}<extra>%{fullData.name}</extra>'
                        : '%{y:,.2f}<extra>%{fullData.name}</extra>'

            if (item.type === 'bar') {
                traces.push({
                    type: 'bar',
                    name: item.label,
                    x: matrix.index,
                    y: values,
                    marker: {
                        color: item.color,
                    },
                    hovertemplate,
                })
            } else {
                traces.push({
                    type: 'scatter',
                    mode: 'lines',
                    name: item.label,
                    x: matrix.index,
                    y: values,

                    line: {
                        color: item.color,
                        width: 2,
                    },

                    fill: item.fill ? 'tozeroy' : 'none',

                    connectgaps: false,
                    hovertemplate,
                })
            }
        }

        return traces
    }, [matrix, series, unit])

    const layout = useMemo<Partial<Layout>>(
        () => ({
            xaxis: {
                type: 'date',
            },

            yaxis: {
                title: {
                    text: axisTitle,
                },

                tickprefix:
                    unit === 'currency' ? '$' : '',

                tickformat:
                    unit === 'percent'
                        ? '.1%'
                        : unit === 'currency'
                            ? ',.0f'
                            : ',.2f',
            },

            showlegend: data.length > 1,

            hovermode: 'x unified',

            margin: {
                l: 85,
                r: 24,
                t: 20,
                b: data.length > 1 ? 80 : 55,
            },
        }),
        [axisTitle, unit, data.length],
    )

    if (data.length === 0) {
        return (
            <EmptyState
                title="No historical series available"
                description="The selected evaluation did not return this time series."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={height}
            ariaLabel={ariaLabel}
        />
    )
}
