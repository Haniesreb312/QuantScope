const MS_PER_DAY = 86_400_000

export function validateDateRange(
    start: string,
    end: string,
    maxDays = 3660,
): string | null {
    if (!start || !end) {
        return 'Both historical dates are required.'
    }

    const startTime = Date.parse(start)
    const endTime = Date.parse(end)

    if (
        !Number.isFinite(startTime) ||
        !Number.isFinite(endTime)
    ) {
        return 'Enter valid historical dates.'
    }

    if (endTime <= startTime) {
        return 'The end date must be later than the start date.'
    }

    const days = (endTime - startTime) / MS_PER_DAY

    if (days > maxDays) {
        return `The historical range cannot exceed ${maxDays} days.`
    }

    return null
}

export function validateAssetSelection(
    symbols: string[],
    minimum = 1,
    maximum = 15,
): string | null {
    const unique = new Set(symbols)

    if (unique.size !== symbols.length) {
        return 'Duplicate assets are not permitted.'
    }

    if (symbols.length < minimum) {
        return `Select at least ${minimum} asset(s).`
    }

    if (symbols.length > maximum) {
        return `Select no more than ${maximum} assets.`
    }

    return null
}
