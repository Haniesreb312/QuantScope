import type { BacktestResponse } from '../../api/types'

import {
    formatDate,
    formatCurrency,
    formatPercent,
} from '../../lib/format'

import EmptyState from '../../components/feedback/EmptyState'

interface TransactionTableProps {
    transactions: NonNullable<
        BacktestResponse['details']
    >['transactions']
}

const headings = [
    'Signal date',
    'Execution date',
    'Transaction type',
    'Effective method',
    'Purchases',
    'Sales',
    'Traded notional',
    'Transaction cost',
    'Gross turnover',
    'Fallback',
]

export default function TransactionTable({
    transactions,
}: TransactionTableProps) {
    if (transactions.length === 0) {
        return (
            <EmptyState
                title="No transactions"
                description="No transaction records were returned."
            />
        )
    }

    return (
        <div className="max-h-[420px] overflow-auto">
            <table className="w-full whitespace-nowrap text-left text-xs">
                <caption className="sr-only">
                    Historical portfolio transaction records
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
                    {transactions.map((transaction, index) => (
                        <tr
                            key={`${transaction.execution_date}-${index}`}
                            className="hover:bg-qs-raised/50"
                        >
                            <td className="p-3">
                                {formatDate(transaction.signal_date)}
                            </td>

                            <th scope="row" className="p-3 font-medium">
                                {formatDate(transaction.execution_date)}
                            </th>

                            <td className="p-3">
                                {transaction.is_initial
                                    ? 'Initial allocation'
                                    : 'Rebalance'}
                            </td>

                            <td className="p-3 capitalize">
                                {transaction.effective_method.replaceAll('_', ' ')}
                            </td>

                            <td className="p-3 tabular-nums">
                                {formatCurrency(transaction.purchases)}
                            </td>

                            <td className="p-3 tabular-nums">
                                {formatCurrency(transaction.sales)}
                            </td>

                            <td className="p-3 tabular-nums">
                                {formatCurrency(transaction.traded_notional)}
                            </td>

                            <td className="p-3 tabular-nums text-qs-warning">
                                {formatCurrency(transaction.transaction_cost)}
                            </td>

                            <td className="p-3 tabular-nums">
                                {formatPercent(transaction.gross_turnover)}
                            </td>

                            <td className="p-3">
                                {transaction.used_fallback ? (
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
    )
}
