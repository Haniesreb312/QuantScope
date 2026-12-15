import type { BacktestResponse } from '../../api/types'

import MetricCard from '../../components/ui/MetricCard'

import {
    formatCurrency,
    formatPercent,
    formatNumber,
    formatInteger,
} from '../../lib/format'

interface BacktestMetricsProps {
    result: BacktestResponse
}

export default function BacktestMetrics({
    result,
}: BacktestMetricsProps) {
    const summary = result.summary

    return (
        <>
            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                <MetricCard
                    label="Final portfolio wealth"
                    value={formatCurrency(summary.final_wealth)}
                    context="After transaction costs"
                />

                <MetricCard
                    label="Total return"
                    value={formatPercent(summary.total_return)}
                    tone={
                        summary.total_return >= 0
                            ? 'positive'
                            : 'negative'
                    }
                />

                <MetricCard
                    label="Annualized volatility"
                    value={formatPercent(
                        summary.annualized_volatility,
                    )}
                    context="Historical risk"
                />

                <MetricCard
                    label="Maximum drawdown"
                    value={formatPercent(
                        summary.maximum_drawdown,
                    )}
                    context="Peak-to-trough loss"
                    tone="negative"
                />
            </div>

            <section className="mt-5">
                <h2 className="mb-3 text-lg font-semibold">
                    Risk-adjusted performance
                </h2>

                <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                    <MetricCard
                        label="Annualized return"
                        value={formatPercent(
                            summary.annualized_return,
                        )}
                    />

                    <MetricCard
                        label="Sharpe ratio"
                        value={formatNumber(summary.sharpe_ratio)}
                    />

                    <MetricCard
                        label="Sortino ratio"
                        value={formatNumber(summary.sortino_ratio)}
                    />

                    <MetricCard
                        label="Calmar ratio"
                        value={formatNumber(summary.calmar_ratio)}
                    />

                    <MetricCard
                        label="Win rate"
                        value={formatPercent(summary.win_rate)}
                    />

                    <MetricCard
                        label="Historical VaR"
                        value={formatPercent(summary.historical_var)}
                        context={`${formatPercent(
                            summary.confidence_level,
                            1,
                        )} confidence`}
                    />

                    <MetricCard
                        label="Historical expected shortfall"
                        value={formatPercent(
                            summary.historical_expected_shortfall,
                        )}
                    />

                    <MetricCard
                        label="Evaluation returns"
                        value={formatInteger(
                            summary.evaluation_returns,
                        )}
                    />
                </div>
            </section>

            <section className="mt-5">
                <h2 className="mb-3 text-lg font-semibold">
                    Strategy execution
                </h2>

                <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                    <MetricCard
                        label="Total transaction costs"
                        value={formatCurrency(
                            summary.total_transaction_cost,
                        )}
                    />

                    <MetricCard
                        label="Annualized rebalance turnover"
                        value={formatPercent(
                            summary.annualized_rebalance_turnover,
                        )}
                    />

                    <MetricCard
                        label="Allocation decisions"
                        value={formatInteger(
                            summary.allocation_count,
                        )}
                    />

                    <MetricCard
                        label="Rebalance count"
                        value={formatInteger(summary.rebalance_count)}
                    />

                    <MetricCard
                        label="Walk-forward folds"
                        value={formatInteger(
                            summary.walk_forward_fold_count,
                        )}
                    />

                    <MetricCard
                        label="Optimization fallbacks"
                        value={formatInteger(summary.fallback_count)}
                        tone={
                            summary.fallback_count > 0
                                ? 'warning'
                                : 'neutral'
                        }
                    />
                </div>
            </section>

            {result.benchmark_symbol && (
                <section className="mt-5">
                    <h2 className="mb-3 text-lg font-semibold">
                        Benchmark comparison — {result.benchmark_symbol}
                    </h2>

                    <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                        <MetricCard
                            label="Benchmark final wealth"
                            value={formatCurrency(
                                summary.benchmark_final_wealth,
                            )}
                        />

                        <MetricCard
                            label="Benchmark total return"
                            value={formatPercent(
                                summary.benchmark_total_return,
                            )}
                        />

                        <MetricCard
                            label="Excess total return"
                            value={
                                summary.excess_total_return == null
                                    ? '—'
                                    : `${formatNumber(
                                        summary.excess_total_return * 100,
                                    )} pp`
                            }
                            context="Percentage-point difference"
                        />

                        <MetricCard
                            label="Relative total return"
                            value={formatPercent(
                                summary.relative_total_return,
                            )}
                        />

                        <MetricCard
                            label="Tracking error"
                            value={formatPercent(
                                summary.tracking_error,
                            )}
                        />

                        <MetricCard
                            label="Information ratio"
                            value={formatNumber(
                                summary.information_ratio,
                            )}
                        />

                        <MetricCard
                            label="Beta"
                            value={formatNumber(summary.beta)}
                        />

                        <MetricCard
                            label="Benchmark correlation"
                            value={formatNumber(summary.correlation)}
                        />
                    </div>
                </section>
            )}
        </>
    )
}
