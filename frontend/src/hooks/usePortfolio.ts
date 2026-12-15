import { useMutation } from '@tanstack/react-query'

import { api } from '../api/services'
import type { PortfolioRequest } from '../api/types'

export function usePortfolio() {
    return useMutation({
        mutationKey: ['portfolio', 'optimize'],

        mutationFn: (request: PortfolioRequest) =>
            api.optimizePortfolio(request),

        retry: false,
    })
}
