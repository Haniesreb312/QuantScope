import type { BacktestRequest } from '../../api/types'

export function validateTrainingWindow(
    windowType: BacktestRequest['window_type'],
    lookback: number,
    minimumTraining: number,
): string | null {
    if (
        !Number.isInteger(lookback) ||
        lookback < 2
    ) {
        return 'Lookback must be an integer of at least 2.'
    }

    if (
        !Number.isInteger(minimumTraining) ||
        minimumTraining < 2
    ) {
        return 'Minimum training observations must be an integer of at least 2.'
    }

    if (
        windowType === 'rolling' &&
        minimumTraining > lookback
    ) {
        return 'Minimum training observations cannot exceed the rolling lookback.'
    }

    return null
}

export function validateTransactionCosts(
    basisPoints: number,
): string | null {
    if (
        !Number.isFinite(basisPoints) ||
        basisPoints < 0
    ) {
        return 'Transaction costs must be non-negative.'
    }

    return null
}

export function validateExecutionDelay(
    delay: number,
): string | null {
    if (
        !Number.isInteger(delay) ||
        delay < 1 ||
        delay > 20
    ) {
        return 'Execution delay must be between 1 and 20 trading periods.'
    }

    return null
}
