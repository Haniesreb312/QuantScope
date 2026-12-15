const MAX_UNSIGNED_64_BIT = 18_446_744_073_709_551_615n

export function validateSimulationCount(
    count: number,
): string | null {
    if (
        !Number.isInteger(count) ||
        count < 1 ||
        count > 10_000
    ) {
        return 'Simulation count must be an integer between 1 and 10,000.'
    }

    return null
}

export function validateHorizon(
    horizon: number,
): string | null {
    if (
        !Number.isInteger(horizon) ||
        horizon < 1 ||
        horizon > 252
    ) {
        return 'Simulation horizon must be between 1 and 252 trading periods.'
    }

    return null
}

export function validateConfidence(
    confidence: number,
): string | null {
    if (
        !Number.isFinite(confidence) ||
        confidence <= 0 ||
        confidence >= 1
    ) {
        return 'Confidence level must be between 0% and 100%, excluding both endpoints.'
    }

    return null
}

export function validateSimulationSeed(
    seed: string,
): string | null {
    const normalized = seed.trim()

    if (normalized.length === 0) {
        return null
    }

    if (!/^[0-9]+$/.test(normalized)) {
        return 'The simulation seed must be a non-negative integer.'
    }

    if (normalized.length > 20) {
        return 'The simulation seed exceeds the supported range.'
    }

    if (BigInt(normalized) > MAX_UNSIGNED_64_BIT) {
        return 'The simulation seed exceeds the unsigned 64-bit range.'
    }

    return null
}

export function parseSimulationSeed(
    seed: string,
): string | null {
    const normalized = seed.trim()

    const error = validateSimulationSeed(normalized)

    if (error) {
        throw new Error(error)
    }

    if (normalized.length === 0) {
        return null
    }

    return BigInt(normalized).toString()
}

export function validateCustomScenario(
    driftAdjustment: number,
    volatilityMultiplier: number,
): string | null {
    if (
        !Number.isFinite(driftAdjustment) ||
        driftAdjustment < -2 ||
        driftAdjustment > 2
    ) {
        return 'Annual log-drift adjustment must be between -200% and 200%.'
    }

    if (
        !Number.isFinite(volatilityMultiplier) ||
        volatilityMultiplier < 0 ||
        volatilityMultiplier > 5
    ) {
        return 'Volatility multiplier must be between 0 and 5.'
    }

    return null
}
