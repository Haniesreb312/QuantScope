import { describe, expect, it } from 'vitest'

import {
    formatCurrency,
    formatDate,
    formatInteger,
    formatNumber,
    formatPercent,
} from './format'

describe('formatNumber', () => {
    it('formats thousands with two decimal places', () => {
        expect(formatNumber(1234567.89))
            .toBe('1,234,567.89')
    })

    it('rounds to the requested precision', () => {
        expect(formatNumber(12.34567, 3))
            .toBe('12.346')
    })

    it('preserves negative values', () => {
        expect(formatNumber(-1234.5))
            .toBe('-1,234.50')
    })

    it('formats zero correctly', () => {
        expect(formatNumber(0)).toBe('0.00')
    })
})

describe('formatInteger', () => {
    it('rounds fractional values', () => {
        expect(formatInteger(1258.7)).toBe('1,259')
    })

    it('formats observation counts', () => {
        expect(formatInteger(18870)).toBe('18,870')
    })
})

describe('formatPercent', () => {
    it('converts fractional returns to percentages', () => {
        expect(formatPercent(0.147297))
            .toBe('14.73%')
    })

    it('formats negative drawdowns', () => {
        expect(formatPercent(-0.26398))
            .toBe('-26.40%')
    })

    it('supports custom precision', () => {
        expect(formatPercent(0.123456, 3))
            .toBe('12.346%')
    })

    it('formats zero probability', () => {
        expect(formatPercent(0)).toBe('0.00%')
    })

    it('formats full allocation', () => {
        expect(formatPercent(1)).toBe('100.00%')
    })
})

describe('formatCurrency', () => {
    it('formats USD by default', () => {
        expect(formatCurrency(100000))
            .toBe('$100,000.00')
    })

    it('supports EUR', () => {
        expect(formatCurrency(1250.5, 'EUR'))
            .toBe('\u20ac1,250.50')
    })

    it('formats negative monetary values', () => {
        expect(formatCurrency(-250.5))
            .toBe('-$250.50')
    })

    it('supports custom decimal precision', () => {
        expect(formatCurrency(1000, 'USD', 0))
            .toBe('$1,000')
    })
})

describe('Invalid numeric values', () => {
    it.each([
        null,
        undefined,
        Number.NaN,
        Number.POSITIVE_INFINITY,
        Number.NEGATIVE_INFINITY,
    ])('handles invalid value %s', (value) => {
        expect(formatNumber(value)).toBe('\u2014')
        expect(formatInteger(value)).toBe('\u2014')
        expect(formatPercent(value)).toBe('\u2014')
        expect(formatCurrency(value)).toBe('\u2014')
    })
})

describe('formatDate', () => {
    it('formats ISO dates', () => {
        expect(formatDate('2024-12-31'))
            .toBe('Dec 31, 2024')
    })

    it('uses UTC for timezone-aware timestamps', () => {
        expect(formatDate('2024-01-01T00:30:00+02:00'))
            .toBe('Dec 31, 2023')
    })

    it('handles leap days', () => {
        expect(formatDate('2024-02-29'))
            .toBe('Feb 29, 2024')
    })

    it.each([
        null,
        undefined,
        '',
        'invalid-date',
    ])('handles invalid date %s', (value) => {
        expect(formatDate(value)).toBe('\u2014')
    })
})