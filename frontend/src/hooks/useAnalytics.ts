import { useMutation } from '@tanstack/react-query'

import { api } from '../api/services'
import type { AnalyticsRequest } from '../api/types'

export function useAnalytics() {
    return useMutation({
        mutationKey: ['analytics'],

        mutationFn: (request: AnalyticsRequest) =>
            api.analytics(request),

        retry: false,
    })
}
