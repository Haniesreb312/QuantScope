import { useMutation } from '@tanstack/react-query'

import { api } from '../api/services'

import type {
    ForecastRequest,
    ResearchRequest,
    ImportanceRequest,
} from '../api/types'

export function useForecast() {
    return useMutation({
        mutationKey: ['ml', 'forecast'],
        mutationFn: (request: ForecastRequest) =>
            api.forecast(request),
        retry: false,
    })
}

export function useResearch() {
    return useMutation({
        mutationKey: ['ml', 'research'],
        mutationFn: (request: ResearchRequest) =>
            api.research(request),
        retry: false,
    })
}

export function useImportance() {
    return useMutation({
        mutationKey: ['ml', 'importance'],
        mutationFn: (request: ImportanceRequest) =>
            api.importance(request),
        retry: false,
    })
}
