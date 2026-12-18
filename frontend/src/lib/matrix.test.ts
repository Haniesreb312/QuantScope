import { describe, expect, it } from 'vitest'

import type { FinancialMatrix } from '../api/types'

import {
    getMatrixColumn,
    matrixToSeries,
    normalizePriceMatrix,
} from './matrix'

function createMatrix(): FinancialMatrix {
    return {
        index: [
            '2024-01-01',
            '2024-01-02',
            '2024-01-03',
        ],
        columns: ['AAPL', 'MSFT'],
        values: [
            [100, 200],
            [110, 180],
            [125, 250],
        ],
    }
}

describe('matrixToSeries', () => {
    it('creates one series per asset', () => {
        const series = matrixToSeries(createMatrix())

        expect(series).toHaveLength(2)
        expect(series[0].name).toBe('AAPL')
        expect(series[1].name).toBe('MSFT')
    })

    it('preserves chronological ordering', () => {
        const matrix = createMatrix()
        const series = matrixToSeries(matrix)

        expect(series[0].x).toEqual(matrix.index)
        expect(series[0].y).toEqual([100, 110, 125])
        expect(series[1].y).toEqual([200, 180, 250])
    })

    it('creates independent date arrays', () => {
        const matrix = createMatrix()
        const series = matrixToSeries(matrix)

        expect(series[0].x).not.toBe(matrix.index)
        expect(series[0].x).not.toBe(series[1].x)
    })

    it('replaces non-finite observations with null', () => {
        const matrix = createMatrix()

        matrix.values[1][0] = Number.NaN
        matrix.values[2][1] = Number.POSITIVE_INFINITY

        const series = matrixToSeries(matrix)

        expect(series[0].y).toEqual([100, null, 125])
        expect(series[1].y).toEqual([200, 180, null])
    })

    it('handles missing rows', () => {
        const matrix = createMatrix()

        matrix.values.pop()

        const series = matrixToSeries(matrix)

        expect(series[0].y).toEqual([100, 110, null])
    })

    it('handles empty matrices', () => {
        expect(matrixToSeries({
            index: [],
            columns: [],
            values: [],
        })).toEqual([])
    })
})

describe('normalizePriceMatrix', () => {
    it('normalizes each asset independently', () => {
        const result = normalizePriceMatrix(createMatrix())

        expect(result.values[0]).toEqual([100, 100])
        expect(result.values[1][0]).toBeCloseTo(110)
        expect(result.values[1][1]).toBeCloseTo(90)
        expect(result.values[2]).toEqual([125, 125])
    })

    it('supports a custom normalization base', () => {
        const result = normalizePriceMatrix(
            createMatrix(),
            1000,
        )

        expect(result.values[0]).toEqual([1000, 1000])
        expect(result.values[2]).toEqual([1250, 1250])
    })

    it('does not mutate the source matrix', () => {
        const matrix = createMatrix()
        const original = structuredClone(matrix)

        normalizePriceMatrix(matrix)

        expect(matrix).toEqual(original)
    })

    it('preserves index and column labels', () => {
        const matrix = createMatrix()
        const result = normalizePriceMatrix(matrix)

        expect(result.index).toEqual(matrix.index)
        expect(result.columns).toEqual(matrix.columns)
        expect(result.index).not.toBe(matrix.index)
        expect(result.columns).not.toBe(matrix.columns)
    })

    it.each([
        0,
        -100,
        Number.NaN,
        Number.POSITIVE_INFINITY,
        Number.NEGATIVE_INFINITY,
    ])('rejects invalid base %s', (base) => {
        expect(() =>
            normalizePriceMatrix(createMatrix(), base),
        ).toThrow('Normalization base must be positive.')
    })

    it.each([
        0,
        -10,
        Number.NaN,
        Number.POSITIVE_INFINITY,
    ])('handles invalid starting price %s', (price) => {
        const matrix = createMatrix()

        matrix.values[0][0] = price

        const result = normalizePriceMatrix(matrix)

        expect(result.values.map((row) => row[0]))
            .toEqual([null, null, null])

        expect(result.values[0][1]).toBe(100)
    })

    it('handles invalid intermediate prices', () => {
        const matrix = createMatrix()

        matrix.values[1][0] = Number.NaN

        const result = normalizePriceMatrix(matrix)

        expect(result.values[1][0]).toBeNull()
        expect(result.values[2][0]).toBe(125)
    })

    it('handles empty matrices', () => {
        const empty = {
            index: [],
            columns: [],
            values: [],
        }

        expect(normalizePriceMatrix(empty)).toEqual(empty)
    })
})

describe('getMatrixColumn', () => {
    it('extracts an existing asset', () => {
        expect(getMatrixColumn(createMatrix(), 'MSFT'))
            .toEqual([200, 180, 250])
    })

    it('returns null for an unknown asset', () => {
        expect(getMatrixColumn(createMatrix(), 'UNKNOWN'))
            .toBeNull()
    })

    it('handles non-finite observations', () => {
        const matrix = createMatrix()

        matrix.values[1][0] = Number.NaN

        expect(getMatrixColumn(matrix, 'AAPL'))
            .toEqual([100, null, 125])
    })

    it('handles incomplete rows', () => {
        const matrix = createMatrix()

        matrix.values[1] = [110]

        expect(getMatrixColumn(matrix, 'MSFT'))
            .toEqual([200, null, 250])
    })
})