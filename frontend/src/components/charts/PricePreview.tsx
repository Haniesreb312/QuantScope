import { useQuery } from '@tanstack/react-query'
import { api } from '../../api/services'
import { formatDate, formatPercent } from '../../lib/format'
import LoadingState from '../feedback/LoadingState'
import ErrorState from '../feedback/ErrorState'

interface Props {
    symbol: string
    lastDate: string
}

export default function PricePreview({ symbol, lastDate }: Props) {
    const day = Date.parse(lastDate)
    const offset = (days: number) => new Date(day + days * 86400000).toISOString().slice(0, 10)
    const query = useQuery({
        queryKey: ['preview', symbol, lastDate],
        queryFn: ({ signal }) => api.historicalPrices({
            symbols: [symbol], start: offset(-365), end: offset(1),
        }, signal),
        staleTime: 300000,
    })
    if (query.isPending) return <LoadingState />
    if (query.isError) return <ErrorState error={query.error} onRetry={() => void query.refetch()} />

    const rows = [...query.data.observations].sort((a, b) => a.date.localeCompare(b.date))
    if (rows.length < 2) return <p>Insufficient observations for a trend.</p>

    const prices = rows.map(row => row.adjusted_close)
    const low = Math.min(...prices)
    const high = Math.max(...prices)
    const change = prices[prices.length - 1] / prices[0] - 1
    const points = prices.map((price, i) => {
        const y = high === low ? 90 : 172 - 164 * (price - low) / (high - low)
        return [600 * i / (prices.length - 1), y].join(',')
    }).join(' ')
    const label = symbol + ' adjusted close'
    const range = low.toFixed(2) + ' – ' + high.toFixed(2) + ' ' + rows[0].currency

    return (
        <figure>
            <figcaption className="flex flex-wrap justify-between gap-2 text-sm">
                <span>{label}</span>
                <strong className={change < 0 ? 'text-qs-negative' : 'text-qs-accent'}>
                    {formatPercent(change)}
                </strong>
            </figcaption>
            <p className="mt-1 text-xs text-qs-muted">Range · {range}</p>
            <svg viewBox="0 0 600 180" preserveAspectRatio="none" className="my-3 h-40 w-full"
                role="img" aria-label={label + ' trend, ' + formatPercent(change) + ' change'}>
                <defs>
                    <linearGradient id="preview-fill" x2="0" y2="1">
                        <stop stopColor="#38e0b4" stopOpacity=".25" />
                        <stop offset="1" stopColor="#38e0b4" stopOpacity="0" />
                    </linearGradient>
                </defs>
                {[10, 50, 90, 130, 170].map(y =>
                    <line key={y} x2="600" y1={y} y2={y} stroke="#293649" />)}
                <polygon points={'0,180 ' + points + ' 600,180'} fill="url(#preview-fill)" />
                <polyline points={points} fill="none" stroke="#38e0b4" strokeWidth="2"
                    vectorEffect="non-scaling-stroke" />
            </svg>
            <div className="flex justify-between text-xs text-qs-muted">
                <span>{formatDate(rows[0].date)}</span>
                <span>{formatDate(rows[rows.length - 1].date)}</span>
            </div>
        </figure>
    )
}
