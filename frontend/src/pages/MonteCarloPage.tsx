import { useAssets } from '../hooks/useApiQueries'
import { useSimulation } from '../hooks/useSimulation'

import {
    formatCurrency,
    formatPercent,
    formatNumber,
    formatInteger,
    formatDate,
} from '../lib/format'

import PageHeader from '../components/ui/PageHeader'
import Panel from '../components/ui/Panel'
import MetricCard from '../components/ui/MetricCard'

import LoadingState from '../components/feedback/LoadingState'
import ErrorState from '../components/feedback/ErrorState'
import EmptyState from '../components/feedback/EmptyState'

import AllocationChart from '../components/charts/AllocationChart'

import SimulationForm from '../features/simulation/SimulationForm'
import WealthFanChart from '../features/simulation/WealthFanChart'
import TerminalWealthChart from '../features/simulation/TerminalWealthChart'

export default function MonteCarloPage() {
    const assetsQuery = useAssets()
    const simulation = useSimulation()

    const result = simulation.data

    return (
        <>
            <PageHeader
                title="Monte Carlo simulation"
                description="Explore hypothetical portfolio wealth distributions, market scenarios and downside risk."
            />

            <Panel title="Simulation configuration">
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
                    <SimulationForm
                        assets={assetsQuery.data?.assets ?? []}
                        pending={simulation.isPending}
                        onSubmit={(request) =>
                            simulation.mutate(request)
                        }
                    />
                )}
            </Panel>

            <div className="mt-5">
                {simulation.isPending ? (
                    <LoadingState message="Generating hypothetical market paths and calculating risk statistics..." />
                ) : simulation.isError ? (
                    <ErrorState error={simulation.error} />
                ) : !result ? (
                    <Panel title="Simulation results">
                        <EmptyState
                            title="Ready for simulation"
                            description="Configure the portfolio, simulation model and market scenario, then run a simulation."
                        />
                    </Panel>
                ) : (
                    <>
                        <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised px-4 py-3 text-xs leading-relaxed text-qs-muted">
                            Last completed simulation
                            {' · '}
                            {result.method === 'gbm'
                                ? 'Geometric Brownian motion'
                                : 'Historical bootstrap'}
                            {' · '}
                            {result.scenario.name.replaceAll('_', ' ')}
                            {' · '}
                            {result.symbols.join(', ')}
                            {' · '}
                            {formatInteger(result.simulation_count)} paths
                            {' · '}
                            {result.horizon} trading periods
                            {' · '}
                            Seed: {result.effective_seed}
                        </div>

                        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                            <MetricCard
                                label="Median terminal wealth"
                                value={formatCurrency(
                                    result.statistics.median_terminal_wealth,
                                )}
                                context="50th percentile outcome"
                            />

                            <MetricCard
                                label="Probability of loss"
                                value={formatPercent(
                                    result.statistics.probability_of_loss,
                                )}
                                context="Below initial capital"
                                tone="negative"
                            />

                            <MetricCard
                                label="Terminal value at risk"
                                value={formatPercent(
                                    result.risk.value_at_risk,
                                )}
                                context={`${formatPercent(
                                    result.risk.confidence_level,
                                    1,
                                )} confidence`}
                                tone="warning"
                            />

                            <MetricCard
                                label="Expected shortfall"
                                value={formatPercent(
                                    result.risk.expected_shortfall,
                                )}
                                context="Average loss in the risk tail"
                                tone="negative"
                            />
                        </div>

                        <div className="mt-5 grid gap-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
                            <Panel
                                title="Projected wealth distribution"
                                description="Hypothetical mean, median and percentile trajectories. Dashed yellow line indicates initial capital."
                            >
                                <WealthFanChart result={result} />
                            </Panel>

                            <Panel
                                title="Terminal wealth distribution"
                                description="Backend-calculated outcome frequencies. Red bins fall below initial capital; gray bins cross the break-even threshold."
                            >
                                <TerminalWealthChart result={result} />
                            </Panel>
                        </div>

                        <section className="mt-5">
                            <h2 className="mb-3 text-lg font-semibold">
                                Terminal outcome statistics
                            </h2>

                            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                                <MetricCard
                                    label="Mean terminal wealth"
                                    value={formatCurrency(
                                        result.statistics.mean_terminal_wealth,
                                    )}
                                />

                                <MetricCard
                                    label="Median total return"
                                    value={formatPercent(
                                        result.statistics.median_return,
                                    )}
                                />

                                <MetricCard
                                    label="Probability of profit"
                                    value={formatPercent(
                                        result.statistics.probability_of_profit,
                                    )}
                                    tone="positive"
                                />

                                <MetricCard
                                    label="Probability of reaching target"
                                    value={formatPercent(
                                        result.statistics.probability_of_target,
                                    )}
                                    context={`Target return: ${formatPercent(
                                        result.target_return,
                                    )}`}
                                />

                                <MetricCard
                                    label="Minimum simulated wealth"
                                    value={formatCurrency(
                                        result.statistics.minimum_terminal_wealth,
                                    )}
                                />

                                <MetricCard
                                    label="Maximum simulated wealth"
                                    value={formatCurrency(
                                        result.statistics.maximum_terminal_wealth,
                                    )}
                                />

                                <MetricCard
                                    label="Terminal wealth deviation"
                                    value={formatCurrency(
                                        result.statistics.terminal_wealth_std,
                                    )}
                                />

                                <MetricCard
                                    label="Mean wealth standard error"
                                    value={formatCurrency(
                                        result.statistics.wealth_standard_error,
                                    )}
                                    context="Monte Carlo sampling uncertainty"
                                />
                            </div>
                        </section>

                        <section className="mt-5">
                            <h2 className="mb-3 text-lg font-semibold">
                                Downside risk
                            </h2>

                            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                                <MetricCard
                                    label="Monetary value at risk"
                                    value={formatCurrency(
                                        result.risk.monetary_value_at_risk,
                                    )}
                                    context="Terminal loss threshold"
                                    tone="warning"
                                />

                                <MetricCard
                                    label="Monetary expected shortfall"
                                    value={formatCurrency(
                                        result.risk.monetary_expected_shortfall,
                                    )}
                                    tone="negative"
                                />

                                <MetricCard
                                    label="Mean maximum drawdown"
                                    value={formatPercent(
                                        result.risk.mean_maximum_drawdown,
                                    )}
                                />

                                <MetricCard
                                    label="Worst maximum drawdown"
                                    value={formatPercent(
                                        result.risk.worst_maximum_drawdown,
                                    )}
                                    tone="negative"
                                />
                            </div>
                        </section>

                        <div className="mt-5 grid gap-4 xl:grid-cols-2">
                            <Panel
                                title="Simulated portfolio allocation"
                                description={result.allocation_method.replaceAll('_', ' ')}
                            >
                                <AllocationChart
                                    weights={result.weights}
                                    height={320}
                                />

                                <div className="mt-4 overflow-x-auto">
                                    <table className="w-full whitespace-nowrap text-left text-sm">
                                        <thead className="bg-qs-raised text-xs text-qs-muted">
                                            <tr>
                                                <th scope="col" className="p-3">
                                                    Asset
                                                </th>
                                                <th scope="col" className="p-3">
                                                    Weight
                                                </th>
                                                <th scope="col" className="p-3">
                                                    Capital
                                                </th>
                                            </tr>
                                        </thead>

                                        <tbody className="divide-y divide-qs-border">
                                            {result.symbols.map((symbol) => (
                                                <tr key={symbol}>
                                                    <th
                                                        scope="row"
                                                        className="p-3 text-qs-accent"
                                                    >
                                                        {symbol}
                                                    </th>
                                                    <td className="p-3 tabular-nums">
                                                        {formatPercent(result.weights[symbol])}
                                                    </td>
                                                    <td className="p-3 tabular-nums">
                                                        {formatCurrency(
                                                            result.capital_allocations[symbol],
                                                        )}
                                                    </td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            </Panel>

                            <Panel title="Scenario and calibration">
                                <p className="text-sm font-medium capitalize text-qs-accent">
                                    {result.scenario.name.replaceAll('_', ' ')}
                                </p>

                                <p className="mt-2 text-sm text-qs-muted">
                                    {result.scenario.description}
                                </p>

                                <dl className="mt-5 divide-y divide-qs-border">
                                    {[
                                        [
                                            'Annual log-drift adjustment',
                                            formatPercent(
                                                result.scenario.annual_log_drift_adjustment,
                                            ),
                                        ],
                                        [
                                            'Volatility multiplier',
                                            `${formatNumber(
                                                result.scenario.volatility_multiplier,
                                            )}×`,
                                        ],
                                        [
                                            'Historical calibration start',
                                            formatDate(result.historical_start),
                                        ],
                                        [
                                            'Historical calibration end',
                                            formatDate(result.historical_end),
                                        ],
                                        [
                                            'Historical return observations',
                                            formatInteger(
                                                result.historical_return_observations,
                                            ),
                                        ],
                                        [
                                            'Portfolio strategy',
                                            result.strategy.replaceAll('_', ' '),
                                        ],
                                        [
                                            'Simulation horizon',
                                            `${result.horizon} trading periods`,
                                        ],
                                        [
                                            'Effective tail observations',
                                            formatNumber(
                                                result.risk.effective_tail_observations,
                                                1,
                                            ),
                                        ],
                                        [
                                            'Effective batch size',
                                            formatInteger(result.effective_batch_size),
                                        ],
                                        [
                                            'Effective seed',
                                            result.effective_seed,
                                        ],
                                        [
                                            'Wealth path memory',
                                            `${formatNumber(
                                                result.wealth_memory_bytes / 1048576,
                                            )} MiB`,
                                        ],
                                    ].map(([label, value]) => (
                                        <div
                                            key={label}
                                            className="flex flex-wrap justify-between gap-2 py-3 text-sm"
                                        >
                                            <dt className="text-qs-muted">
                                                {label}
                                            </dt>

                                            <dd className="break-all font-medium tabular-nums text-qs-text">
                                                {value}
                                            </dd>
                                        </div>
                                    ))}
                                </dl>
                            </Panel>
                        </div>

                        <div className="mt-5 rounded-qs-md border border-qs-warning/30 bg-qs-warning/5 p-4">
                            <h3 className="text-sm font-medium text-qs-warning">
                                Simulation limitations
                            </h3>

                            <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                                These outcomes are hypothetical and depend on
                                historical calibration, model assumptions,
                                portfolio allocation and market scenarios.
                                Percentile bands describe simulated outcomes
                                at individual trading periods, not guaranteed
                                bounds for entire future wealth paths.
                                Simulation results do not constitute forecasts
                                or investment recommendations.
                            </p>
                        </div>
                    </>
                )}
            </div>
        </>
    )
}
