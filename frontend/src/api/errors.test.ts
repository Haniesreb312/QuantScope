import { expect, it } from 'vitest'
import { ApiError, getErrorMessage } from './errors'

it.each([
    { status: 404, text: 'The requested historical data was not found.' },
    { status: 429, text: 'Another calculation is running. Please retry shortly.' },
    { status: 500, text: 'The server could not complete the request.' },
    { status: 503, text: 'The historical data service is currently unavailable.' },
])('maps $status to a user-facing message', ({ status, text }) => {
    expect(getErrorMessage(new ApiError('internal', status, 'ERROR'))).toBe(text)
})

it.each([0, 400, 422])('preserves actionable messages for %i', (status) => {
    expect(getErrorMessage(new ApiError('Try again', status, 'ERROR'))).toBe('Try again')
})

it('handles ordinary errors and unknown values', () => {
    expect(getErrorMessage(new Error('Offline'))).toBe('Offline')
    expect(getErrorMessage(null)).toBe('An unexpected error occurred.')
})
