import type { FinancialMatrix } from '../api/types'

export interface MatrixSeries {
    name: string
    x: string[]
    y: (number | null)[]
}

export function matrixToSeries(
    matrix: FinancialMatrix,
): MatrixSeries[] {
    return matrix.columns.map((column, columnIndex) => ({
        name: column,

        x: [...matrix.index],

        y: matrix.index.map((_, rowIndex) => {
            const value =
                matrix.values[rowIndex]?.[columnIndex]

            return (
                typeof value === 'number' &&
                Number.isFinite(value)
            )
                ? value
                : null
        }),
    }))
}

export function normalizePriceMatrix(
    matrix: FinancialMatrix,
    base = 100,
): FinancialMatrix {
    if (
        !Number.isFinite(base) ||
        base <= 0
    ) {
        throw new Error(
            'Normalization base must be positive.',
        )
    }

    const firstRow = matrix.values[0]

    const bases = matrix.columns.map(
        (_, columnIndex) => {
            const value = firstRow?.[columnIndex]

            return (
                typeof value === 'number' &&
                Number.isFinite(value) &&
                value > 0
            )
                ? value
                : null
        },
    )

    return {
        index: [...matrix.index],
        columns: [...matrix.columns],

        values: matrix.values.map((row) =>
            matrix.columns.map((_, columnIndex) => {
                const value = row[columnIndex]
                const startingValue = bases[columnIndex]

                if (
                    typeof value !== 'number' ||
                    !Number.isFinite(value) ||
                    startingValue == null
                ) {
                    return null
                }

                return (value / startingValue) * base
            }),
        ),
    }
}

export function getMatrixColumn(
    matrix: FinancialMatrix,
    column: string,
): (number | null)[] | null {
    const columnIndex = matrix.columns.indexOf(column)

    if (columnIndex < 0) {
        return null
    }

    return matrix.index.map((_, rowIndex) => {
        const value = matrix.values[rowIndex]?.[columnIndex]

        return (
            typeof value === 'number' &&
            Number.isFinite(value)
        )
            ? value
            : null
    })
}
