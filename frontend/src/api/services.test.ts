import { beforeEach, expect, it, vi } from 'vitest'
import { apiRequest } from './client'
import { api } from './services'

vi.mock('./client', () => ({ apiRequest: vi.fn() }))

beforeEach(() => {
    vi.mocked(apiRequest).mockClear()
})

for (const [name, path] of [
    ['health', '/health'],
    ['readiness', '/ready'],
    ['assets', '/api/v1/assets'],
] as const) {
    it(`forwards the signal for ${name}`, async () => {
        const { signal } = new AbortController()
        await api[name](signal)
        expect(apiRequest).toHaveBeenCalledWith(path, { signal })
    })
}

it('encodes an asset as a single URL segment', async () => {
    const { signal } = new AbortController()
    await api.asset('A/B #1', signal)
    expect(apiRequest).toHaveBeenCalledWith('/api/v1/assets/A%2FB%20%231', { signal })
})

it('passes market filters as query parameters', async () => {
    const { signal } = new AbortController()
    const query = { symbol: 'SPY', symbols: ['SPY'], start: '2024-01-01', end: '2024-02-01' }
    await api.historicalPrices(query as unknown as Parameters<typeof api.historicalPrices>[0], signal)
    expect(apiRequest).toHaveBeenCalledWith('/api/v1/market/prices', { query, signal })
})

for (const [name, path] of [
    ['analytics', 'analytics'],
    ['optimizePortfolio', 'portfolio/optimize'],
    ['simulation', 'simulation'],
    ['backtest', 'backtesting'],
    ['forecast', 'ml/forecast'],
    ['research', 'ml/research'],
    ['importance', 'ml/importance'],
] as const) {
    it(`posts ${name} to the correct route with cancellation support`, async () => {
        const { signal } = new AbortController()
        // Only transport is under test. Schema validation belongs to the API.
        const body = { start: '2024-01-01', end: '2024-02-01', symbol: 'SPY', symbols: ['SPY'] }
        const send = api[name] as unknown as (input: typeof body, signal: AbortSignal) => Promise<unknown>
        await send(body, signal)
        expect(apiRequest).toHaveBeenCalledTimes(1)
        expect(apiRequest).toHaveBeenCalledWith('/api/v1/' + path, { method: 'POST', body, signal })
    })
}
