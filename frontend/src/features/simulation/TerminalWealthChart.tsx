import { useMemo } from 'react'

import type { Data, Layout } from 'plotly.js'
import type { SimulationResponse } from '../../api/types'

import FinancialChart from '../../components/charts/FinancialChart'
import EmptyState from '../../components/feedback/EmptyState'

interface TerminalWealthChartProps {
    result: SimulationResponse
}

export default function TerminalWealthChart({
    result,
}: TerminalWealthChartProps) {
    const data = useMemo<Data[]>(() => {
        const bins = result.terminal_wealth_histogram

        return [
            {
                type: 'bar',

                name: 'Simulated outcomes',

                x: bins.map(
                    (bin) => (bin.lower + bin.upper) / 2,
                ),

                y: bins.map((bin) => bin.count),

                width: bins.map(
                    (bin) => bin.upper - bin.lower,
                ),

                customdata: bins.map((bin) => [
                    bin.lower,
                    bin.upper,
                ]),

                marker: {
                    color: bins.map((bin) => {
                        if (bin.upper <= result.initial_capital) {
                            return '#f16b7b'
                        }

                        if (bin.lower >= result.initial_capital) {
                            return '#38e0b4'
                        }

                        return '#a0aec0'
                    }),

                    line: {
                        color: '#090e17',
                        width: 1,
                    },
                },

                hovertemplate:
                    'Range: $%{customdata[0]:,.2f} – $%{customdata[1]:,.2f}<br>Outcomes: %{y}<extra></extra>',
            },
        ]
    }, [result])

    const layout = useMemo<Partial<Layout>>(
        () => ({
            xaxis: {
                title: {
                    text: 'Terminal wealth (USD)',
                },

                tickprefix: '$',
                tickformat: ',.0f',
            },

            yaxis: {
                title: {
                    text: 'Simulation count',
                },
            },

            hovermode: 'closest',
            showlegend: false,
            bargap: 0,

            margin: {
                l: 65,
                r: 20,
                t: 20,
                b: 65,
            },

            shapes: [
                {
                    type: 'line',
                    xref: 'x',
                    yref: 'paper',

                    x0: result.initial_capital,
                    x1: result.initial_capital,
                    y0: 0,
                    y1: 1,

                    line: {
                        color: '#f2c46d',
                        width: 2,
                        dash: 'dash',
                    },
                },
            ],
        }),
        [result.initial_capital],
    )

    if (result.terminal_wealth_histogram.length === 0) {
        return (
            <EmptyState
                title="No distribution available"
                description="Run a simulation to retrieve terminal wealth outcomes."
            />
        )
    }

    return (
        <FinancialChart
            data={data}
            layout={layout}
            height={350}
            ariaLabel="Distribution of hypothetical terminal portfolio wealth"
        />
    )
}
