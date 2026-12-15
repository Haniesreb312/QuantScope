import { useEffect, useRef, useState } from 'react'

import type {
    Data,
    Layout,
    Config,
} from 'plotly.js'

import LoadingState from '../feedback/LoadingState'
import ErrorState from '../feedback/ErrorState'

interface FinancialChartProps {
    data: Data[]
    layout?: Partial<Layout>
    height?: number
    ariaLabel?: string
}

const chartLayout: Partial<Layout> = {
    autosize: true,

    paper_bgcolor: '#090e17',
    plot_bgcolor: '#090e17',

    font: {
        family: 'Inter, system-ui, sans-serif',
        color: '#a0aec0',
        size: 12,
    },

    margin: {
        l: 58,
        r: 24,
        t: 24,
        b: 55,
    },

    hovermode: 'x unified',

    hoverlabel: {
        bgcolor: '#192536',
        bordercolor: '#293649',
        font: {
            color: '#f1f5f9',
        },
    },

    xaxis: {
        gridcolor: '#293649',
        zerolinecolor: '#293649',
        linecolor: '#293649',
        automargin: true,
    },

    yaxis: {
        gridcolor: '#293649',
        zerolinecolor: '#293649',
        linecolor: '#293649',
        automargin: true,
    },

    legend: {
        orientation: 'h',
        x: 0,
        y: -0.2,
        font: {
            color: '#a0aec0',
        },
    },

    colorway: [
        '#38e0b4',
        '#598bfa',
        '#f2c46d',
        '#f16b7b',
        '#a78bfa',
        '#67e8f9',
        '#fb923c',
        '#c4b5fd',
    ],
}

const chartConfig: Partial<Config> = {
    responsive: true,
    displaylogo: false,
    displayModeBar: true,
    scrollZoom: false,
}

export default function FinancialChart({
    data,
    layout,
    height = 340,
    ariaLabel = 'Historical financial chart',
}: FinancialChartProps) {
    const containerRef = useRef<HTMLDivElement>(null)

    const [loading, setLoading] = useState(true)
    const [error, setError] = useState<Error | null>(null)

    useEffect(() => {
        const element = containerRef.current

        if (!element) {
            return
        }

        let disposed = false
        let cleanup: (() => void) | undefined

        async function renderChart() {
            setLoading(true)
            setError(null)

            try {
                const { default: Plotly } = await import(
                    'plotly.js-basic-dist-min'
                )

                if (disposed || !element) {
                    return
                }

                cleanup = () => {
                    Plotly.purge(element)
                }

                await Plotly.react(
                    element,
                    data,
                    {
                        ...chartLayout,
                        ...layout,

                        xaxis: {
                            ...chartLayout.xaxis,
                            ...layout?.xaxis,
                        },

                        yaxis: {
                            ...chartLayout.yaxis,
                            ...layout?.yaxis,
                        },

                        height,
                    },
                    chartConfig,
                )

                if (disposed) {
                    Plotly.purge(element)
                    return
                }

                const observer = new ResizeObserver(() => {
                    if (
                        !disposed &&
                        element.clientWidth > 0
                    ) {
                        void Promise.resolve(
                            Plotly.Plots.resize(element),
                        ).catch(() => undefined)
                    }
                })

                observer.observe(element)

                cleanup = () => {
                    observer.disconnect()
                    Plotly.purge(element)
                }

                setLoading(false)
            } catch (cause) {
                if (!disposed) {
                    setError(
                        cause instanceof Error
                            ? cause
                            : new Error('Unable to render chart.'),
                    )

                    setLoading(false)
                }
            }
        }

        void renderChart()

        return () => {
            disposed = true
            cleanup?.()
        }
    }, [data, layout, height])

    return (
        <div className="relative min-w-0 overflow-hidden rounded-qs-md bg-qs-background">
            {loading && (
                <LoadingState message="Preparing financial chart..." />
            )}

            {error && <ErrorState error={error} />}

            <div
                ref={containerRef}
                role="region"
                aria-label={ariaLabel}
                className="w-full"
                style={{
                    height,
                    visibility:
                        loading || error ? 'hidden' : 'visible',
                }}
            />
        </div>
    )
}
