// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import PricePreview from './PricePreview'

const prices = vi.hoisted(() => vi.fn())
vi.mock('../../api/services', () => ({ api: { historicalPrices: prices } }))

afterEach(cleanup)

function show() {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } })
    render(<QueryClientProvider client={client}>
        <PricePreview symbol="GLD" lastDate="2024-12-31" />
    </QueryClientProvider>)
}

it('includes the last available day and computes return in chronological order', async () => {
    prices.mockResolvedValueOnce({ observations: [
        { date: '2024-12-31', adjusted_close: 80, currency: 'USD' },
        { date: '2024-01-01', adjusted_close: 100, currency: 'USD' },
    ] })
    show()
    expect(await screen.findByText('-20.00%')).toBeTruthy()
    expect(prices).toHaveBeenCalledWith(
        { symbols: ['GLD'], start: '2024-01-01', end: '2025-01-01' }, expect.anything(),
    )
})

it('draws a flat price history without dividing by zero', async () => {
    prices.mockResolvedValueOnce({ observations: ['2024-12-30', '2024-12-31'].map(date =>
        ({ date, adjusted_close: 42, currency: 'USD' })) })
    show()
    const chart = await screen.findByRole('img')
    expect(chart.querySelector('polyline')?.getAttribute('points')).toBe('0,90 600,90')
})

it('explains missing history without inventing a return', async () => {
    prices.mockResolvedValueOnce({ observations: [] })
    show()
    expect(await screen.findByText(/Insufficient observations/)).toBeTruthy()
    expect(screen.queryByRole('img')).toBeNull()
})

it('offers a retry when price retrieval fails', async () => {
    prices.mockRejectedValueOnce(new Error('Offline'))
    show()
    expect(await screen.findByRole('button', { name: 'Retry request' })).toBeTruthy()
})
