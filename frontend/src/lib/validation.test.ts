import { describe, expect, it } from 'vitest'

import {
    validateAssetSelection,
    validateDateRange,
} from './validation'

describe('validateDateRange', () => {
    it('accepts a valid historical range', () => {
        expect(validateDateRange(
            '2020-01-02',
            '2025-01-01',
        )).toBeNull()
    })

    it('rejects missing start dates', () => {
        expect(validateDateRange('', '2025-01-01'))
            .toBe('Both historical dates are required.')
    })

    it('rejects missing end dates', () => {
        expect(validateDateRange('2020-01-01', ''))
            .toBe('Both historical dates are required.')
    })

    it('rejects invalid start dates', () => {
        expect(validateDateRange('invalid', '2025-01-01'))
            .toBe('Enter valid historical dates.')
    })

    it('rejects invalid end dates', () => {
        expect(validateDateRange('2020-01-01', 'invalid'))
            .toBe('Enter valid historical dates.')
    })

    it('rejects identical dates', () => {
        expect(validateDateRange(
            '2024-01-01',
            '2024-01-01',
        )).toBe('The end date must be later than the start date.')
    })

    it('rejects reversed dates', () => {
        expect(validateDateRange(
            '2025-01-01',
            '2020-01-01',
        )).toBe('The end date must be later than the start date.')
    })

    it('accepts the exact maximum range', () => {
        expect(validateDateRange(
            '2024-01-01',
            '2024-01-31',
            30,
        )).toBeNull()
    })

    it('rejects ranges exceeding the maximum', () => {
        expect(validateDateRange(
            '2024-01-01',
            '2024-02-01',
            30,
        )).toBe('The historical range cannot exceed 30 days.')
    })

    it('accounts for leap years', () => {
        expect(validateDateRange(
            '2024-02-28',
            '2024-03-01',
            1,
        )).toBe('The historical range cannot exceed 1 days.')
    })
})

describe('validateAssetSelection', () => {
    it('accepts a single asset', () => {
        expect(validateAssetSelection(['SPY']))
            .toBeNull()
    })

    it('accepts multiple unique assets', () => {
        expect(validateAssetSelection([
            'SPY',
            'AAPL',
            'MSFT',
        ])).toBeNull()
    })

    it('rejects empty selections', () => {
        expect(validateAssetSelection([]))
            .toBe('Select at least 1 asset(s).')
    })

    it('rejects duplicate assets', () => {
        expect(validateAssetSelection([
            'AAPL',
            'MSFT',
            'AAPL',
        ])).toBe('Duplicate assets are not permitted.')
    })

    it('enforces a custom minimum', () => {
        expect(validateAssetSelection(['SPY'], 2))
            .toBe('Select at least 2 asset(s).')
    })

    it('enforces a custom maximum', () => {
        expect(validateAssetSelection(
            ['SPY', 'AAPL', 'MSFT'],
            1,
            2,
        )).toBe('Select no more than 2 assets.')
    })

    it('accepts exactly fifteen assets', () => {
        const symbols = Array.from(
            { length: 15 },
            (_, index) => `ASSET${index}`,
        )

        expect(validateAssetSelection(symbols))
            .toBeNull()
    })

    it('rejects more than fifteen assets', () => {
        const symbols = Array.from(
            { length: 16 },
            (_, index) => `ASSET${index}`,
        )

        expect(validateAssetSelection(symbols))
            .toBe('Select no more than 15 assets.')
    })
})