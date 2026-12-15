import { useMemo } from 'react'
import type { Data, Layout } from 'plotly.js'

import type { PortfolioResponse } from '../../api/types'

import FinancialChart from '../../components/charts/FinancialChart'
import EmptyState from '../../components/feedback/EmptyState'

interface EfficientFrontierChartProps {
    result: PortfolioResponse
}

const layout: Partial<Layout> = {
    xaxis: {
        title: {
            text: 'Expected annual volatility',
        },
        tickformat: '.1%',
    },

    yaxis: {
        title: {
            text: 'Expected annual return',
        },
        tickformat: '.1%',
    },

    hovermode: 'closest',
    showlegend: true,

    margin: {
        l: 75,
        r: 24,
        t: 20,
        b: 85,
    },
}

export default function EfficientFrontierChart({
    result,
}: EfficientFrontierChartProps) {
    const data = useMemo<Data[]>(() => {
        const frontier = result.frontier

        if (!frontier) {
            return []
        }

        const matrix = frontier.points

        const volatilityIndex =
            matrix.columns.indexOf('volatility')

        const returnIndex =
            matrix.columns.indexOf('expected_return')

        if (
            volatilityIndex < 0 ||
            returnIndex < 0
        ) {
            return []
        }

        const points = matrix.values.flatMap((row) => {
            const volatility = row[volatilityIndex]
            const expectedReturn = row[returnIndex]

            if (
                typeof volatility !== 'number' ||
                typeof expectedReturn !== 'number' ||
                !Number.isFinite(volatility) ||
                !Number.isFinite(expectedReturn)
            ) {
                return []
            }

            return [{
                volatility,
                expectedReturn,
            }]
        })

        if (points.length === 0) {
            return []
        }

        points.sort(
            (left, right) =>
                left.volatility - right.volatility,
        )

        return [
            {
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Efficient frontier',

                x: points.map((point) => point.volatility),
                y: points.map((point) => point.expectedReturn),

                line: {
                    color: '#38e0b4',
                    width: 2,
                },

                marker: {
                    size: 4,
                },

                hovertemplate:
                    'Volatility: %{x:.2%}<br>Expected return: %{y:.2%}<extra>Frontier</extra>',
            },

            {
                type: 'scatter',
                mode: 'markers',
                name: 'Minimum variance',

                x: [frontier.minimum_variance.volatility],
                y: [frontier.minimum_variance.expected_return],

                marker: {
                    color: '#598bfa',
                    size: 12,
                    symbol: 'diamond',
                },

                hovertemplate:
                    'Volatility: %{x:.2%}<br>Expected return: %{y:.2%}<extra>Minimum variance</extra>',
            },

            {
                type: 'scatter',
                mode: 'markers',
                name: 'Selected portfolio',

                x: [result.expected_portfolio_volatility],
                y: [result.expected_portfolio_return],

                marker: {
                    color: '#f2c46d',
                    size: 15,
                    symbol: 'circle-open',
                    line: {
                        width: 3,
                    },
                },

                hovertemplate:
                    'Volatility: %{x:.2%}<br>Expected return: %{y:.2%}<extra>Selected portfolio</extra>',
            },
        ]
    }, [result])

    if (data.length === 0) {
        return (
            <EmptyState
                title="No efficient frontier available"
                description="Enable efficient frontier calculation before optimizing the portfolio."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={350}
            ariaLabel="Efficient frontier showing expected portfolio return against expected annual volatility"
        />
    )
}
