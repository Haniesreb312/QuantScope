interface WeightConstraints {
    minimum: number
    maximum: number
    assetCount: number
}

const TOLERANCE = 1e-8

export function validateWeightConstraints({
    minimum,
    maximum,
    assetCount,
}: WeightConstraints): string | null {
    if (
        !Number.isFinite(minimum) ||
        !Number.isFinite(maximum)
    ) {
        return 'Enter valid allocation boundaries.'
    }

    if (
        minimum < 0 ||
        maximum > 1 ||
        minimum > maximum
    ) {
        return 'Weights must satisfy 0% ≤ minimum ≤ maximum ≤ 100%.'
    }

    if (assetCount < 1) {
        return 'Select at least one asset.'
    }

    if (minimum * assetCount > 1 + TOLERANCE) {
        return 'The minimum weights exceed 100% in total.'
    }

    if (maximum * assetCount < 1 - TOLERANCE) {
        return 'The maximum weights cannot produce a fully invested portfolio.'
    }

    return null
}

export function validateCustomWeights(
    symbols: string[],
    weights: Record<string, number>,
    minimum: number,
    maximum: number,
): string | null {
    let total = 0

    for (const symbol of symbols) {
        const weight = weights[symbol]

        if (
            weight === undefined ||
            !Number.isFinite(weight)
        ) {
            return `Enter a valid weight for ${symbol}.`
        }

        if (
            weight < minimum - TOLERANCE ||
            weight > maximum + TOLERANCE
        ) {
            return `${symbol} violates the allocation boundaries.`
        }

        total += weight
    }

    if (Math.abs(total - 1) > TOLERANCE) {
        return 'Custom allocation weights must sum to 100%.'
    }

    return null
}

export function validateInitialCapital(
    capital: number,
): string | null {
    if (!Number.isFinite(capital) || capital <= 0) {
        return 'Initial capital must be a positive number.'
    }

    return null
}
