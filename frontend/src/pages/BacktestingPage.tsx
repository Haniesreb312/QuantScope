import { useAssets } from '../hooks/useApiQueries'
import { useBacktest } from '../hooks/useBacktest'

import {
    formatDate,
    formatInteger,
} from '../lib/format'

import PageHeader from '../components/ui/PageHeader'
import Panel from '../components/ui/Panel'

import LoadingState from '../components/feedback/LoadingState'
import ErrorState from '../components/feedback/ErrorState'
import EmptyState from '../components/feedback/EmptyState'

import BacktestForm from '../features/backtesting/BacktestForm'
import BacktestMetrics from '../features/backtesting/BacktestMetrics'
import BacktestSeriesChart from '../features/backtesting/BacktestSeriesChart'
import BacktestDiagnostics from '../features/backtesting/BacktestDiagnostics'

export default function BacktestingPage() {
    const assetsQuery = useAssets()
    const backtest = useBacktest()

    const result = backtest.data

    return (
        <>
            <PageHeader
                title="Strategy backtesting"
                description="Evaluate historical portfolio strategies using chronological allocation decisions, transaction costs and benchmark comparisons."
            />

            <Panel title="Strategy configuration">
                {assetsQuery.isPending ? (
                    <LoadingState message="Loading available instruments..." />
                ) : assetsQuery.isError ? (
                    <ErrorState
                        error={assetsQuery.error}
                        onRetry={() => {
                            void assetsQuery.refetch()
                        }}
                    />
                ) : (
                    <BacktestForm
                        assets={assetsQuery.data?.assets ?? []}
                        pending={backtest.isPending}
                        onSubmit={(request) =>
                            backtest.mutate(request)
                        }
                    />
                )}
            </Panel>

            <div className="mt-5">
                {backtest.isPending ? (
                    <LoadingState message="Executing historical allocation decisions and evaluating strategy performance..." />
                ) : backtest.isError ? (
                    <ErrorState error={backtest.error} />
                ) : !result ? (
                    <Panel title="Historical strategy evaluation">
                        <EmptyState
                            title="Ready for backtesting"
                            description="Configure the allocation method, training window and historical execution assumptions to evaluate a strategy."
                        />
                    </Panel>
                ) : (
                    <>
                        <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised px-4 py-3 text-xs leading-relaxed text-qs-muted">
                            Last completed backtest
                            {' · '}
                            {result.symbols.join(', ')}
                            {' · '}
                            Evaluation:
                            {' '}
                            {formatDate(result.summary.evaluation_start)}
                            {' – '}
                            {formatDate(result.summary.evaluation_end)}
                            {' · '}
                            Benchmark: {result.benchmark_symbol ?? 'None'}
                        </div>

                        {result.summary.fallback_count > 0 && (
                            <div
                                role="status"
                                className="mb-5 rounded-qs-md border border-qs-warning/30 bg-qs-warning/5 p-4"
                            >
                                <h3 className="text-sm font-medium text-qs-warning">
                                    Optimization fallbacks recorded
                                </h3>

                                <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                                    {formatInteger(
                                        result.summary.fallback_count,
                                    )}{' '}
                                    allocation decisions required the configured
                                    fallback policy. Inspect the walk-forward
                                    diagnostics for the affected decisions.
                                </p>
                            </div>
                        )}

                        <BacktestMetrics result={result} />

                        <div className="mt-5">
                            <Panel
                                title="Historical portfolio wealth"
                                description="Portfolio wealth after transaction costs, compared with the selected benchmark over the same evaluation period."
                            >
                                <BacktestSeriesChart
                                    matrix={result.performance}
                                    series={[
                                        {
                                            column: 'wealth',
                                            label: 'Portfolio',
                                            color: '#38e0b4',
                                        },
                                        {
                                            column: 'benchmark_wealth',
                                            label: result.benchmark_symbol
                                                ? `Benchmark (${result.benchmark_symbol})`
                                                : 'Benchmark',
                                            color: '#598bfa',
                                        },
                                    ]}
                                    unit="currency"
                                    axisTitle="Portfolio wealth (USD)"
                                    ariaLabel="Historical portfolio and benchmark wealth"
                                    height={380}
                                />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Cumulative performance"
                                description="Historical cumulative returns measured from the beginning of the evaluation period."
                            >
                                <BacktestSeriesChart
                                    matrix={result.performance}
                                    series={[
                                        {
                                            column: 'cumulative_return',
                                            label: 'Portfolio return',
                                            color: '#38e0b4',
                                        },
                                        {
                                            column: 'benchmark_cumulative_return',
                                            label: 'Benchmark return',
                                            color: '#598bfa',
                                        },
                                    ]}
                                    unit="percent"
                                    axisTitle="Cumulative return"
                                    ariaLabel="Historical cumulative portfolio and benchmark returns"
                                />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Historical drawdown"
                                description="Decline in portfolio wealth relative to its previous historical peak."
                            >
                                <BacktestSeriesChart
                                    matrix={result.performance}
                                    series={[
                                        {
                                            column: 'drawdown',
                                            label: 'Portfolio drawdown',
                                            color: '#f16b7b',
                                            fill: true,
                                        },
                                    ]}
                                    unit="percent"
                                    axisTitle="Drawdown"
                                    ariaLabel="Historical portfolio drawdown"
                                    height={300}
                                />
                            </Panel>
                        </div>

                        <div className="mt-5 grid gap-4 xl:grid-cols-2">
                            <Panel
                                title="Transaction costs over time"
                                description="Historical execution costs associated with portfolio allocation and rebalancing."
                            >
                                <BacktestSeriesChart
                                    matrix={result.performance}
                                    series={[
                                        {
                                            column: 'transaction_cost',
                                            label: 'Transaction cost',
                                            color: '#f2c46d',
                                            type: 'bar',
                                        },
                                    ]}
                                    unit="currency"
                                    axisTitle="Transaction cost (USD)"
                                    ariaLabel="Historical transaction costs"
                                    height={300}
                                />
                            </Panel>

                            <Panel
                                title="Portfolio turnover"
                                description="Gross portfolio turnover associated with historical trading activity."
                            >
                                <BacktestSeriesChart
                                    matrix={result.performance}
                                    series={[
                                        {
                                            column: 'gross_turnover',
                                            label: 'Gross turnover',
                                            color: '#598bfa',
                                            type: 'bar',
                                        },
                                    ]}
                                    unit="percent"
                                    axisTitle="Gross turnover"
                                    ariaLabel="Historical gross portfolio turnover"
                                    height={300}
                                />
                            </Panel>
                        </div>

                        {result.benchmark_symbol && (
                            <div className="mt-5">
                                <Panel
                                    title="Relative wealth"
                                    description="Portfolio wealth divided by benchmark wealth. Values above 1 indicate greater accumulated wealth than the benchmark."
                                >
                                    <BacktestSeriesChart
                                        matrix={result.performance}
                                        series={[
                                            {
                                                column: 'relative_wealth',
                                                label: 'Relative wealth',
                                                color: '#a78bfa',
                                            },
                                        ]}
                                        unit="number"
                                        axisTitle="Portfolio / benchmark"
                                        ariaLabel="Portfolio wealth relative to benchmark wealth"
                                        height={300}
                                    />
                                </Panel>
                            </div>
                        )}

                        <BacktestDiagnostics result={result} />

                        <div className="mt-5 rounded-qs-md border border-qs-warning/30 bg-qs-warning/5 p-4">
                            <h3 className="text-sm font-medium text-qs-warning">
                                Backtesting limitations
                            </h3>

                            <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                                Historical strategy evaluation depends on the
                                selected dataset, allocation rules, training
                                windows and execution assumptions.
                                Chronological evaluation reduces look-ahead
                                bias but does not eliminate survivorship bias,
                                strategy selection bias or model uncertainty.
                                Historical results do not guarantee future
                                investment performance.
                            </p>
                        </div>
                    </>
                )}
            </div>
        </>
    )
}
