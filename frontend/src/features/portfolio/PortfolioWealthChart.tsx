import { useMemo } from 'react'

import type { Data, Layout } from 'plotly.js'
import type { PortfolioResponse } from '../../api/types'

import FinancialChart from '../../components/charts/FinancialChart'
import EmptyState from '../../components/feedback/EmptyState'

interface PortfolioWealthChartProps {
    performance: PortfolioResponse['performance']
}

const layout: Partial<Layout> = {
    xaxis: {
        type: 'date',
    },

    yaxis: {
        title: {
            text: 'Portfolio wealth (USD)',
        },
        tickprefix: '$',
        tickformat: ',.0f',
    },

    showlegend: false,

    margin: {
        l: 85,
        r: 24,
        t: 20,
        b: 55,
    },
}

export default function PortfolioWealthChart({
    performance,
}: PortfolioWealthChartProps) {
    const data = useMemo<Data[]>(() => {
        const points = performance.wealth

        return [
            {
                type: 'scatter',
                mode: 'lines',

                name: 'Portfolio wealth',

                x: points.map((point) => point.index),
                y: points.map((point) => point.value),

                line: {
                    color: '#38e0b4',
                    width: 2,
                },

                fill: 'tozeroy',
                fillcolor: 'rgba(56,224,180,0.07)',

                hovertemplate:
                    '$%{y:,.2f}<extra>Portfolio wealth</extra>',
            },
        ]
    }, [performance])

    if (performance.wealth.length === 0) {
        return (
            <EmptyState
                title="No historical wealth data"
                description="Construct a portfolio to evaluate its historical performance."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={350}
            ariaLabel="Historical portfolio wealth in US dollars"
        />
    )
}
