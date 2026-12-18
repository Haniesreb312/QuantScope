// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ApiError } from '../../api/errors'
import EmptyState from './EmptyState'
import ErrorState from './ErrorState'
import LoadingState from './LoadingState'

afterEach(cleanup)

it('announces the default loading message and hides the spinner from screen readers', () => {
    render(<LoadingState />)
    const status = screen.getByRole('status')
    expect(status.textContent).toContain('Loading historical data...')
    expect(status.querySelector('[aria-hidden="true"]')).not.toBeNull()
})

it('updates the status when the task changes', () => {
    const { rerender } = render(<LoadingState />)
    rerender(<LoadingState message="Running backtest" />)
    expect(screen.getByRole('status').textContent?.trim()).toBe('Running backtest')
})

it('shows instructions for an empty selection without raising an alert', () => {
    render(<EmptyState title="No assets" description="Select a symbol" />)
    expect(screen.getByText('No assets')).toBeTruthy()
    expect(screen.getByText('Select a symbol')).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
})

it('shows an alert without a retry button when no handler is available', () => {
    render(<ErrorState error={new Error('Offline')} />)
    expect(screen.getByRole('alert').textContent).toContain('Offline')
    expect(screen.queryByRole('button')).toBeNull()
})

it('shows indexed fields and general validation errors separately', () => {
    const error = new ApiError('Invalid input', 422, 'VALIDATION', [
        { location: ['body', 'symbols', 0], message: 'Unknown symbol' },
        { location: [], message: 'Invalid range' },
    ])
    render(<ErrorState error={error} />)
    expect(screen.getAllByRole('listitem').map(item => item.textContent?.trim()))
        .toEqual(['body.symbols.0: Unknown symbol', 'Invalid range'])
})

it('replaces an internal server message with a safe explanation', () => {
    render(<ErrorState error={new ApiError('internal trace', 500, 'ERROR')} />)
    const alert = screen.getByRole('alert')
    expect(alert.textContent).toContain('The server could not complete the request.')
    expect(alert.textContent).not.toContain('internal trace')
})

it('retries once on click and avoids submitting a surrounding form', async () => {
    const user = userEvent.setup()
    const retry = vi.fn()
    const submit = vi.fn()
    render(<form onSubmit={submit}><ErrorState error={null} onRetry={retry} /></form>)
    await user.click(screen.getByRole('button', { name: 'Retry request' }))
    expect(retry).toHaveBeenCalledTimes(1)
    expect(submit).not.toHaveBeenCalled()
})

it('supports keyboard retry', async () => {
    const user = userEvent.setup()
    const retry = vi.fn()
    render(<ErrorState error={null} onRetry={retry} />)
    await user.tab()
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Retry request' }))
    await user.keyboard('{Enter}')
    expect(retry).toHaveBeenCalledTimes(1)
})
