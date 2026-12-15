import type { BacktestResponse } from '../../api/types'

import {
    formatDate,
    formatInteger,
    formatPercent,
    formatCurrency,
} from '../../lib/format'

import EmptyState from '../../components/feedback/EmptyState'

type WalkForward = NonNullable<
    BacktestResponse['details']
>['walk_forward']

interface WalkForwardTableProps {
    evaluation: WalkForward
}

const headings = [
    'Fold',
    'Training start',
    'Training end',
    'Training observations',
    'Execution date',
    'Evaluation start',
    'Evaluation end',
    'Effective method',
    'Net return',
    'Transaction cost',
    'Fallback',
]

export default function WalkForwardTable({
    evaluation,
}: WalkForwardTableProps) {
    if (evaluation.folds.length === 0) {
        return (
            <EmptyState
                title="No walk-forward folds"
                description="No historical evaluation folds were returned."
            />
        )
    }

    return (
        <>
            <div className="mb-4 flex flex-wrap gap-5 text-xs text-qs-muted">
                <span>
                    Folds: {formatInteger(evaluation.fold_count)}
                </span>

                <span>
                    Profitable folds:{' '}
                    {formatInteger(evaluation.profitable_fold_count)}
                </span>

                <span>
                    Profitable frequency:{' '}
                    {formatPercent(
                        evaluation.profitable_fold_frequency,
                    )}
                </span>

                <span>
                    Fallback folds:{' '}
                    {formatInteger(evaluation.fallback_fold_count)}
                </span>
            </div>

            <div className="max-h-[420px] overflow-auto">
                <table className="w-full whitespace-nowrap text-left text-xs">
                    <caption className="sr-only">
                        Chronological walk-forward evaluation results
                    </caption>

                    <thead className="sticky top-0 bg-qs-raised text-qs-muted">
                        <tr>
                            {headings.map((heading) => (
                                <th
                                    key={heading}
                                    scope="col"
                                    className="p-3 font-medium"
                                >
                                    {heading}
                                </th>
                            ))}
                        </tr>
                    </thead>

                    <tbody className="divide-y divide-qs-border">
                        {evaluation.folds.map((fold) => (
                            <tr
                                key={fold.fold_number}
                                className="hover:bg-qs-raised/50"
                            >
                                <th scope="row" className="p-3">
                                    {fold.fold_number}
                                </th>

                                <td className="p-3">
                                    {formatDate(fold.training_start)}
                                </td>

                                <td className="p-3">
                                    {formatDate(fold.training_end)}
                                </td>

                                <td className="p-3">
                                    {formatInteger(
                                        fold.training_return_count,
                                    )}
                                </td>

                                <td className="p-3">
                                    {formatDate(fold.execution_date)}
                                </td>

                                <td className="p-3">
                                    {formatDate(fold.evaluation_start)}
                                </td>

                                <td className="p-3">
                                    {formatDate(fold.evaluation_end)}
                                </td>

                                <td className="p-3 capitalize">
                                    {fold.effective_method.replaceAll('_', ' ')}
                                </td>

                                <td
                                    className={`p-3 tabular-nums ${fold.net_return < 0
                                            ? 'text-qs-negative'
                                            : 'text-qs-accent'
                                        }`}
                                >
                                    {formatPercent(fold.net_return)}
                                </td>

                                <td className="p-3 tabular-nums">
                                    {formatCurrency(fold.transaction_cost)}
                                </td>

                                <td
                                    className="p-3"
                                    title={fold.fallback_reason ?? undefined}
                                >
                                    {fold.used_fallback ? (
                                        <span className="text-qs-warning">
                                            Yes
                                        </span>
                                    ) : (
                                        'No'
                                    )}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </>
    )
}
