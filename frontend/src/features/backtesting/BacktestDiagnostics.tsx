import type { BacktestResponse } from '../../api/types'

import {
    formatCurrency,
    formatPercent,
    formatInteger,
    formatDate,
} from '../../lib/format'

import Panel from '../../components/ui/Panel'
import MetricCard from '../../components/ui/MetricCard'

import AllocationHistoryChart from './AllocationHistoryChart'
import WalkForwardTable from './WalkForwardTable'
import TransactionTable from './TransactionTable'

interface BacktestDiagnosticsProps {
    result: BacktestResponse
}

export default function BacktestDiagnostics({
    result,
}: BacktestDiagnosticsProps) {
    const details = result.details

    if (!details) {
        return (
            <div className="mt-5">
                <Panel title="Detailed strategy diagnostics">
                    <p className="text-sm text-qs-muted">
                        Enable detailed transactions and walk-forward
                        results in the advanced configuration to inspect
                        historical allocation decisions.
                    </p>
                </Panel>
            </div>
        )
    }

    const evaluation = details.walk_forward

    return (
        <>
            <section className="mt-5">
                <h2 className="mb-3 text-lg font-semibold">
                    Transaction cost breakdown
                </h2>

                <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                    <MetricCard
                        label="Initial allocation cost"
                        value={formatCurrency(
                            details.initial_transaction_cost,
                        )}
                    />

                    <MetricCard
                        label="Rebalancing costs"
                        value={formatCurrency(
                            details.rebalance_transaction_cost,
                        )}
                    />

                    <MetricCard
                        label="Total traded notional"
                        value={formatCurrency(
                            details.total_traded_notional,
                        )}
                    />

                    <MetricCard
                        label="Cumulative gross turnover"
                        value={formatPercent(
                            details.cumulative_gross_turnover,
                        )}
                    />
                </div>
            </section>

            <div className="mt-5">
                <Panel
                    title="Realized portfolio allocation"
                    description="Actual portfolio weights throughout historical strategy execution."
                >
                    <AllocationHistoryChart
                        weights={details.realized_weights}
                    />
                </Panel>
            </div>

            <section className="mt-5">
                <h2 className="mb-3 text-lg font-semibold">
                    Walk-forward evaluation
                </h2>

                <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                    <MetricCard
                        label="Evaluation folds"
                        value={formatInteger(evaluation.fold_count)}
                    />

                    <MetricCard
                        label="Profitable folds"
                        value={formatPercent(
                            evaluation.profitable_fold_frequency,
                        )}
                    />

                    <MetricCard
                        label="Compounded net return"
                        value={formatPercent(
                            evaluation.compounded_net_return,
                        )}
                    />

                    <MetricCard
                        label="Fallback folds"
                        value={formatInteger(
                            evaluation.fallback_fold_count,
                        )}
                        tone={
                            evaluation.fallback_fold_count > 0
                                ? 'warning'
                                : 'neutral'
                        }
                    />
                </div>
            </section>

            <div className="mt-5">
                <Panel
                    title="Chronological evaluation folds"
                    description="Training, execution and evaluation dates for each historical allocation."
                >
                    <WalkForwardTable evaluation={evaluation} />
                </Panel>
            </div>

            <div className="mt-5">
                <Panel
                    title="Transaction history"
                    description="Historical purchases, sales, turnover and transaction costs."
                >
                    <TransactionTable
                        transactions={details.transactions}
                    />
                </Panel>
            </div>

            <div className="mt-5">
                <Panel title="Evaluation provenance">
                    <dl className="divide-y divide-qs-border">
                        {[
                            [
                                'Historical start',
                                formatDate(
                                    result.summary.historical_start,
                                ),
                            ],
                            [
                                'Historical end',
                                formatDate(
                                    result.summary.historical_end,
                                ),
                            ],
                            [
                                'Evaluation start',
                                formatDate(
                                    result.summary.evaluation_start,
                                ),
                            ],
                            [
                                'Evaluation end',
                                formatDate(
                                    result.summary.evaluation_end,
                                ),
                            ],
                            [
                                'Historical observations',
                                formatInteger(
                                    result.summary.historical_observations,
                                ),
                            ],
                            [
                                'Evaluation returns',
                                formatInteger(
                                    evaluation.evaluation_return_count,
                                ),
                            ],
                            [
                                'Estimated optimization work',
                                formatInteger(
                                    details.estimated_optimization_work,
                                ),
                            ],
                            [
                                'Best fold',
                                formatInteger(
                                    evaluation.best_fold_number,
                                ),
                            ],
                            [
                                'Worst fold',
                                formatInteger(
                                    evaluation.worst_fold_number,
                                ),
                            ],
                            [
                                'Fallback policy',
                                result.summary.fallback_policy
                                    .replaceAll('_', ' '),
                            ],
                        ].map(([label, value]) => (
                            <div
                                key={label}
                                className="flex flex-wrap justify-between gap-2 py-3 text-sm"
                            >
                                <dt className="text-qs-muted">
                                    {label}
                                </dt>

                                <dd className="font-medium tabular-nums text-qs-text">
                                    {value}
                                </dd>
                            </div>
                        ))}
                    </dl>
                </Panel>
            </div>
        </>
    )
}
