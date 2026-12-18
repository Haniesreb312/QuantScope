// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest'
import { useState } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Asset } from '../../api/types'
import AssetSelector from './AssetSelector'
import ConnectionStatus from './ConnectionStatus'
import DateRangeFields from './DateRangeFields'
import MetricCard from './MetricCard'
import NumericField from './NumericField'
import PageHeader from './PageHeader'
import Panel from './Panel'

afterEach(cleanup)

const assets = [
    { symbol: 'AAPL', name: 'Apple' },
    { symbol: 'MSFT', name: 'Microsoft' },
    { symbol: 'GLD', name: 'Gold Trust' },
] as Asset[]

function Picker() {
    const [selected, setSelected] = useState<string[]>([])
    return <AssetSelector assets={assets} selected={selected} onChange={setSelected} maxAssets={2} />
}

describe('AssetSelector', () => {
    const apple = () => screen.getByRole('checkbox', { name: /AAPL/ })
    const gold = () => screen.getByRole('checkbox', { name: /GLD/ })
    const search = () => screen.getByRole('searchbox', { name: 'Search assets' })

    it('shows an empty selection and the default limit', () => {
        render(<AssetSelector assets={assets} selected={[]} onChange={vi.fn()} />)
        expect(screen.getByRole('group')).toHaveAccessibleName('Assets (0/15)')
        expect(screen.getByText('No assets selected')).toBeVisible()
    })

    it('matches company names and symbols regardless of case or outer spaces', async () => {
        const user = userEvent.setup()
        render(<Picker />)
        await user.type(search(), '  MiCro  ')
        expect(screen.getAllByRole('checkbox')).toHaveLength(1)
        expect(screen.getByRole('checkbox')).toHaveAccessibleName(/MSFT/)
        await user.clear(search())
        await user.type(search(), 'aapl')
        expect(apple()).toBeVisible()
    })

    it('recovers from an empty search without losing the selection', async () => {
        const user = userEvent.setup()
        render(<Picker />)
        await user.click(apple())
        await user.type(search(), 'zzz')
        expect(screen.getByText('No matching assets')).toBeVisible()
        expect(screen.queryByRole('checkbox')).toBeNull()
        await user.clear(search())
        expect(apple()).toBeChecked()
    })

    it('blocks extra selections but permits replacing an asset at the limit', async () => {
        const user = userEvent.setup()
        render(<Picker />)
        await user.click(apple())
        await user.click(screen.getByRole('checkbox', { name: /MSFT/ }))
        expect(gold()).toBeDisabled()
        await user.click(gold())
        expect(gold()).not.toBeChecked()
        await user.click(apple())
        expect(gold()).toBeEnabled()
        await user.click(gold())
        expect(gold()).toBeChecked()
        expect(screen.getByRole('group')).toHaveAccessibleName('Assets (2/2)')
    })

    it('removes a selection even when the search hides its checkbox', async () => {
        const user = userEvent.setup()
        render(<Picker />)
        await user.click(apple())
        await user.type(search(), 'gold')
        await user.click(screen.getByRole('button', { name: 'Remove AAPL' }))
        expect(screen.getByText('No assets selected')).toBeVisible()
        expect(gold()).toBeVisible()
    })

    it('appends a symbol in selection order without mutating the input', async () => {
        const selected = ['GLD']
        const change = vi.fn()
        render(<AssetSelector assets={assets} selected={selected} onChange={change} />)
        await userEvent.setup().click(apple())
        expect(change).toHaveBeenCalledWith(['GLD', 'AAPL'])
        expect(selected).toEqual(['GLD'])
    })

    it('locks search, removal and checkboxes when disabled', async () => {
        const change = vi.fn()
        render(<AssetSelector disabled assets={assets} selected={['GLD']} onChange={change} />)
        expect(search()).toBeDisabled()
        expect(screen.getByRole('button', { name: 'Remove GLD' })).toBeDisabled()
        expect(apple()).toBeDisabled()
        await userEvent.setup().click(apple())
        expect(change).not.toHaveBeenCalled()
    })
})

const queries = vi.hoisted(() => ({ health: vi.fn(), ready: vi.fn() }))
vi.mock('../../hooks/useApiQueries', () => ({
    useHealth: queries.health,
    useReadiness: queries.ready,
}))

describe('ConnectionStatus', () => {
    const health = { data: { status: 'ok' }, isFetching: false, isError: false, refetch: vi.fn() }
    const ready = { ...health, data: { status: 'ready', database: 'connected' }, refetch: vi.fn() }
    const refresh = () => screen.getByRole('button', { name: 'Refresh status' })

    beforeEach(() => {
        vi.clearAllMocks()
        queries.health.mockReturnValue(health)
        queries.ready.mockReturnValue(ready)
    })

    it('announces a healthy API and database', () => {
        render(<ConnectionStatus />)
        expect(screen.getByRole('status')).toHaveTextContent('API and database connected')
    })

    it('refreshes both checks once per click', async () => {
        render(<ConnectionStatus />)
        await userEvent.setup().click(refresh())
        expect(health.refetch).toHaveBeenCalledTimes(1)
        expect(ready.refetch).toHaveBeenCalledTimes(1)
    })

    it.each(['health', 'ready'] as const)('blocks duplicate refresh while checking %s', async key => {
        queries[key].mockReturnValue({ ...(key === 'health' ? health : ready), isFetching: true })
        render(<ConnectionStatus />)
        expect(screen.getByRole('status')).toHaveTextContent('Checking services')
        expect(refresh()).toBeDisabled()
        await userEvent.setup().click(refresh())
        expect(health.refetch).not.toHaveBeenCalled()
        expect(ready.refetch).not.toHaveBeenCalled()
    })

    it('prioritizes API failure over stale success data', () => {
        queries.health.mockReturnValue({ ...health, isError: true })
        queries.ready.mockReturnValue({ ...ready, isError: true })
        render(<ConnectionStatus />)
        expect(screen.getByRole('status')).toHaveTextContent('API unavailable')
    })

    it('reports readiness failure despite a cached connection', () => {
        queries.ready.mockReturnValue({ ...ready, isError: true })
        render(<ConnectionStatus />)
        expect(screen.getByRole('status')).toHaveTextContent('Database unavailable')
    })

    it('updates the status after the database recovers', () => {
        queries.ready.mockReturnValue({ ...ready, data: { status: 'ready', database: 'disconnected' } })
        const { rerender } = render(<ConnectionStatus />)
        expect(screen.getByRole('status')).toHaveTextContent('Database unavailable')
        queries.ready.mockReturnValue(ready)
        rerender(<ConnectionStatus />)
        expect(screen.getByRole('status')).toHaveTextContent('API and database connected')
    })
})

describe('DateRangeFields', () => {
    const dates = () => ({
        start: '2024-01-01', end: '2025-01-01', onStartChange: vi.fn(), onEndChange: vi.fn(),
    })
    const start = () => screen.getByLabelText('Start date (inclusive)')
    const end = () => screen.getByLabelText('End date (exclusive)')

    it('labels both required boundaries with the correct dates', () => {
        render(<DateRangeFields {...dates()} />)
        expect(start()).toBeRequired()
        expect(end()).toBeRequired()
        expect(start()).toHaveValue('2024-01-01')
        expect(end()).toHaveValue('2025-01-01')
    })

    it('routes each change to its own handler', () => {
        const props = dates()
        render(<DateRangeFields {...props} />)
        fireEvent.change(start(), { target: { value: '2024-02-29' } })
        expect(props.onStartChange).toHaveBeenCalledWith('2024-02-29')
        expect(props.onEndChange).not.toHaveBeenCalled()
        fireEvent.change(end(), { target: { value: '2024-12-01' } })
        expect(props.onEndChange).toHaveBeenCalledWith('2024-12-01')
        expect(props.onStartChange).toHaveBeenCalledTimes(1)
    })

    it('disables both dates during a calculation', () => {
        render(<DateRangeFields {...dates()} disabled />)
        expect(start()).toBeDisabled()
        expect(end()).toBeDisabled()
    })
})

describe('NumericField', () => {
    const input = () => screen.getByRole('spinbutton', { name: 'Capital' })

    it('emits numbers for fractional input', () => {
        const change = vi.fn()
        render(<NumericField label="Capital" value={100} onChange={change} />)
        fireEvent.change(input(), { target: { value: '42.75' } })
        expect(change).toHaveBeenCalledWith(42.75)
    })

    it('distinguishes cleared input from zero', async () => {
        const change = vi.fn()
        render(<NumericField label="Capital" value={0} onChange={change} />)
        expect(input()).toHaveValue(0)
        await userEvent.setup().clear(input())
        expect(change).toHaveBeenCalledWith(NaN)
    })

    it('renders a nonfinite value as an empty required field', () => {
        render(<NumericField label="Capital" value={NaN} onChange={vi.fn()} />)
        expect(input()).toHaveValue(null)
        expect(input()).toBeRequired()
        expect(input()).toBeInvalid()
    })

    it('applies minimum, maximum, step and disabled state', () => {
        render(<NumericField label="Capital" value={100} min={10} max={200}
            step={5} disabled onChange={vi.fn()} />)
        expect(input()).toHaveAttribute('min', '10')
        expect(input()).toHaveAttribute('max', '200')
        expect(input()).toHaveAttribute('step', '5')
        expect(input()).toBeDisabled()
    })
})

it('preserves a zero metric with its context', () => {
    render(<MetricCard label="Losses" value={0} context="Last year" />)
    const card = screen.getByRole('article')
    expect(card).toHaveTextContent('Losses')
    expect(card).toHaveTextContent('Last year')
    expect(screen.getByText('0')).toBeVisible()
})

it('uses a page heading and a subordinate panel heading', () => {
    render(<>
        <PageHeader title="Research" description="Explore assets" />
        <Panel title="Returns" description="Annualized"><p>12%</p></Panel>
    </>)
    expect(screen.getByRole('heading', { level: 1, name: 'Research' })).toBeVisible()
    expect(screen.getByRole('heading', { level: 2, name: 'Returns' })).toBeVisible()
    for (const text of ['Explore assets', 'Annualized', '12%']) expect(screen.getByText(text)).toBeVisible()
})

it('renders panel children without an empty heading', () => {
    render(<Panel>Portfolio details</Panel>)
    expect(screen.queryByRole('heading')).toBeNull()
    expect(screen.getByText('Portfolio details')).toBeVisible()
})
