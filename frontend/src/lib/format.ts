type NumericValue = number | null | undefined

function isValidNumber(
    value: NumericValue,
): value is number {
    return (
        typeof value === 'number' &&
        Number.isFinite(value)
    )
}

export function formatNumber(
    value: NumericValue,
    digits = 2,
): string {
    if (!isValidNumber(value)) {
        return '—'
    }

    return new Intl.NumberFormat('en-US', {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
    }).format(value)
}

export function formatInteger(
    value: NumericValue,
): string {
    return formatNumber(value, 0)
}

export function formatPercent(
    value: NumericValue,
    digits = 2,
): string {
    if (!isValidNumber(value)) {
        return '—'
    }

    return new Intl.NumberFormat('en-US', {
        style: 'percent',
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
    }).format(value)
}

export function formatCurrency(
    value: NumericValue,
    currency = 'USD',
    digits = 2,
): string {
    if (!isValidNumber(value)) {
        return '—'
    }

    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency,
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
    }).format(value)
}

export function formatDate(
    value: string | null | undefined,
): string {
    if (!value) {
        return '—'
    }

    const date = new Date(value)

    if (!Number.isFinite(date.getTime())) {
        return '—'
    }

    return new Intl.DateTimeFormat('en-US', {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        timeZone: 'UTC',
    }).format(date)
}
