import { useAssets } from '../hooks/useApiQueries'
import { usePortfolio } from '../hooks/usePortfolio'

import {
    formatCurrency,
    formatPercent,
    formatNumber,
    formatDate,
} from '../lib/format'

import PageHeader from '../components/ui/PageHeader'
import Panel from '../components/ui/Panel'
import MetricCard from '../components/ui/MetricCard'

import LoadingState from '../components/feedback/LoadingState'
import ErrorState from '../components/feedback/ErrorState'
import EmptyState from '../components/feedback/EmptyState'

import AllocationChart from '../components/charts/AllocationChart'

import PortfolioForm from '../features/portfolio/PortfolioForm'
import EfficientFrontierChart from '../features/portfolio/EfficientFrontierChart'
import PortfolioAllocationTable from '../features/portfolio/PortfolioAllocationTable'
import PortfolioWealthChart from '../features/portfolio/PortfolioWealthChart'

export default function PortfolioOptimizerPage() {
    const assetsQuery = useAssets()
    const portfolio = usePortfolio()

    const result = portfolio.data

    return (
        <>
            <PageHeader
                title="Portfolio optimizer"
                description="Construct long-only portfolios and evaluate historical risk, return and diversification."
            />

            <Panel title="Optimization configuration">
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
                    <PortfolioForm
                        assets={assetsQuery.data?.assets ?? []}
                        pending={portfolio.isPending}
                        onSubmit={(request) =>
                            portfolio.mutate(request)
                        }
                    />
                )}
            </Panel>

            <div className="mt-5">
                {portfolio.isPending ? (
                    <LoadingState message="Calculating portfolio allocation and historical performance..." />
                ) : portfolio.isError ? (
                    <ErrorState error={portfolio.error} />
                ) : !result ? (
                    <Panel title="Portfolio analysis">
                        <EmptyState
                            title="Ready for optimization"
                            description="Select your assets, optimization method and allocation constraints to begin."
                        />
                    </Panel>
                ) : (
                    <>
                        <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised px-4 py-3 text-xs leading-relaxed text-qs-muted">
                            {result.method.replaceAll('_', ' ')}
                            {' · '}
                            {result.symbols.join(', ')}
                            {' · '}
                            {formatDate(result.first_observation)}
                            {' – '}
                            {formatDate(result.last_observation)}
                            {' · '}
                            {result.strategy.replaceAll('_', ' ')}
                            {' · '}
                            In-sample research
                        </div>

                        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                            <MetricCard
                                label="Expected annual return"
                                value={formatPercent(
                                    result.expected_portfolio_return,
                                )}
                                context="Historical return estimate"
                            />

                            <MetricCard
                                label="Expected annual volatility"
                                value={formatPercent(
                                    result.expected_portfolio_volatility,
                                )}
                                context="Estimated portfolio risk"
                            />

                            <MetricCard
                                label="Expected Sharpe ratio"
                                value={formatNumber(
                                    result.expected_sharpe_ratio,
                                )}
                                context="Risk-adjusted return estimate"
                            />

                            <MetricCard
                                label="Historical final wealth"
                                value={formatCurrency(
                                    result.performance.final_wealth,
                                )}
                                context="In-sample historical evaluation"
                            />
                        </div>

                        <div className="mt-5 grid gap-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
                            <Panel
                                title="Efficient frontier"
                                description="Expected annual return versus expected annual volatility."
                            >
                                <EfficientFrontierChart
                                    result={result}
                                />
                            </Panel>

                            <Panel
                                title="Portfolio allocation"
                                description="Positive portfolio weights returned by the optimization engine."
                            >
                                <AllocationChart
                                    weights={result.weights}
                                    height={350}
                                />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Allocation and risk contribution"
                                description="Asset-level allocation, expected returns and contributions to portfolio risk."
                            >
                                <PortfolioAllocationTable
                                    assets={result.asset_summary}
                                />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Historical portfolio wealth"
                                description="Historical wealth trajectory using the constructed portfolio."
                            >
                                <PortfolioWealthChart
                                    performance={result.performance}
                                />
                            </Panel>
                        </div>

                        <section className="mt-5">
                            <h2 className="mb-3 text-lg font-semibold">
                                Historical performance
                            </h2>

                            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                                <MetricCard
                                    label="Total return"
                                    value={formatPercent(
                                        result.performance.total_return,
                                    )}
                                />

                                <MetricCard
                                    label="Annualized return"
                                    value={formatPercent(
                                        result.performance.annualized_return,
                                    )}
                                />

                                <MetricCard
                                    label="Maximum drawdown"
                                    value={formatPercent(
                                        result.performance.max_drawdown,
                                    )}
                                    context="Historical peak-to-trough loss"
                                    tone="negative"
                                />

                                <MetricCard
                                    label="Historical Sharpe ratio"
                                    value={formatNumber(
                                        result.performance.sharpe_ratio,
                                    )}
                                />
                            </div>
                        </section>

                        <section className="mt-5">
                            <h2 className="mb-3 text-lg font-semibold">
                                Diversification and risk
                            </h2>

                            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                                <MetricCard
                                    label="Diversification ratio"
                                    value={formatNumber(
                                        result.risk.diversification_ratio,
                                    )}
                                />

                                <MetricCard
                                    label="Effective asset count"
                                    value={formatNumber(
                                        result.risk.effective_asset_count,
                                    )}
                                />

                                <MetricCard
                                    label="Largest allocation"
                                    value={formatPercent(
                                        result.risk.largest_weight,
                                    )}
                                />

                                <MetricCard
                                    label="Historical periodic VaR"
                                    value={formatPercent(
                                        result.performance.historical_var,
                                    )}
                                    context="95% confidence"
                                />
                            </div>
                        </section>

                        <div className="mt-5 rounded-qs-md border border-qs-warning/30 bg-qs-warning/5 p-4">
                            <h3 className="text-sm font-medium text-qs-warning">
                                Research limitations
                            </h3>

                            <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                                Portfolio weights are estimated using the
                                selected historical sample. Evaluating those
                                weights over the same sample does not establish
                                independent out-of-sample performance.
                                Historical returns are not guaranteed future
                                outcomes.
                            </p>
                        </div>
                    </>
                )}
            </div>
        </>
    )
}
