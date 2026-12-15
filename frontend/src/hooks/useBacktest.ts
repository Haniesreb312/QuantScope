import { useMutation } from '@tanstack/react-query'
import { api } from '../api/services'
import type { BacktestRequest } from '../api/types'

export function useBacktest() {
    return useMutation({
        mutationKey: ['backtesting'],

        mutationFn: (request: BacktestRequest) =>
            api.backtest(request),

        retry: false,
    })
}
