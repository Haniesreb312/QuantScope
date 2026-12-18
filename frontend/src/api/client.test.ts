import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { apiRequest } from './client'
import { ApiError } from './errors'

vi.mock('../app/config', () => ({
    config: { apiBaseUrl: 'https://test.invalid', apiTimeoutMs: 5000 },
}))

const request = vi.fn<typeof fetch>()

beforeEach(() => {
    request.mockReset()
    vi.stubGlobal('fetch', request)
})

afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
})

it('returns JSON and sends a GET without a content type or body', async () => {
    request.mockResolvedValueOnce(Response.json({ count: 15 }))
    expect(await apiRequest('/assets')).toEqual({ count: 15 })
    const [url, options] = request.mock.calls[0]
    expect(url).toBe('https://test.invalid/assets')
    expect(options?.method).toBe('GET')
    expect(options?.body).toBeUndefined()
    const headers = new Headers(options?.headers)
    expect(headers.get('accept')).toBe('application/json')
    expect(headers.has('content-type')).toBe(false)
})

it('repeats query keys, encodes symbols and preserves zero and false', async () => {
    request.mockResolvedValueOnce(Response.json({}))
    await apiRequest('/prices', {
        query: { symbol: ['A&B', 'X+Y'], page: 0, details: false, a: null, b: undefined },
    })
    const url = new URL(String(request.mock.calls[0][0]))
    expect([...url.searchParams]).toEqual([
        ['symbol', 'A&B'], ['symbol', 'X+Y'], ['page', '0'], ['details', 'false'],
    ])
})

it('serializes a nested POST body without rounding a string seed', async () => {
    request.mockResolvedValueOnce(Response.json({}))
    const body = { seed: '18446744073709551615', weights: { SPY: 1 } }
    await apiRequest('/simulation', { method: 'POST', body })
    const options = request.mock.calls[0][1]
    expect(options?.method).toBe('POST')
    expect(new Headers(options?.headers).get('content-type')).toBe('application/json')
    expect(options?.body).toBe(JSON.stringify(body))
})

it('keeps valid field errors and drops malformed details', async () => {
    request.mockResolvedValueOnce(Response.json({
        error: {
            message: 'Invalid input', code: 'VALIDATION',
            details: [null, { message: 7 }, { message: 'Unknown', location: ['symbols', 0, false] },
                { message: 'Required' }],
        },
    }, { status: 422 }))
    await expect(apiRequest('/test')).rejects.toMatchObject({
        name: 'ApiError', status: 422, code: 'VALIDATION', message: 'Invalid input',
        details: [{ message: 'Unknown', location: ['symbols', 0] }, { message: 'Required', location: [] }],
    })
})

it.each([429, 500, 503])('preserves structured HTTP %i failures', async (status) => {
    request.mockResolvedValueOnce(Response.json({
        error: { code: 'BUSY', message: 'Retry later' },
    }, { status }))
    const result = apiRequest('/test')
    await expect(result).rejects.toBeInstanceOf(ApiError)
    await expect(result).rejects.toMatchObject({ status, code: 'BUSY', details: [] })
})

it.each(['<html>bad gateway</html>', '{}', '{"error":{"code":3}}'])(
    'handles unexpected error bodies safely: %s', async (body) => {
        request.mockResolvedValueOnce(new Response(body, { status: 502 }))
        await expect(apiRequest('/test')).rejects.toMatchObject({
            status: 502, code: 'HTTP_ERROR', message: 'Request failed with status 502.',
        })
    },
)

it('distinguishes malformed success JSON from connection failures', async () => {
    request.mockResolvedValueOnce(new Response('invalid'))
    await expect(apiRequest('/test')).rejects.toMatchObject({ code: 'INVALID_RESPONSE', status: 0 })
})

it('maps fetch failures to a network error', async () => {
    request.mockRejectedValueOnce(new TypeError('offline'))
    await expect(apiRequest('/test')).rejects.toMatchObject({ code: 'NETWORK_ERROR', status: 0 })
})

function waitForAbort() {
    request.mockImplementationOnce((_url, options) => new Promise<Response>((_resolve, reject) => {
        const signal = options?.signal
        if (!signal) throw new Error('Missing abort signal')
        const stop = () => reject(new DOMException('Cancelled', 'AbortError'))
        if (signal.aborted) stop()
        else signal.addEventListener('abort', stop, { once: true })
    }))
}

it('aborts at the requested timeout', async () => {
    vi.useFakeTimers()
    waitForAbort()
    const result = apiRequest('/test', { timeoutMs: 20 })
    const check = expect(result).rejects.toMatchObject({ code: 'REQUEST_TIMEOUT', status: 0 })
    vi.advanceTimersByTime(19)
    expect(request.mock.calls[0][1]?.signal?.aborted).toBe(false)
    vi.advanceTimersByTime(1)
    await check
})

it.each([true, false])('keeps caller cancellation distinct, already aborted: %s', async (early) => {
    waitForAbort()
    const controller = new AbortController()
    if (early) controller.abort()
    const result = apiRequest('/test', { signal: controller.signal })
    if (!early) controller.abort()
    await expect(result).rejects.toMatchObject({ name: 'AbortError' })
})

it('clears the timeout and detaches the caller after success', async () => {
    vi.useFakeTimers()
    const controller = new AbortController()
    request.mockResolvedValueOnce(Response.json({}))
    await apiRequest('/test', { signal: controller.signal })
    expect(vi.getTimerCount()).toBe(0)
    controller.abort()
    expect(request.mock.calls[0][1]?.signal?.aborted).toBe(false)
})
