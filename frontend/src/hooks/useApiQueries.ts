import { useQuery } from '@tanstack/react-query'
import { api } from '../api/services'

export const queryKeys = {
    health: ['api', 'health'] as const,
    readiness: ['api', 'readiness'] as const,
    assets: ['assets'] as const,

    asset: (symbol: string) =>
        ['assets', symbol] as const,
}

export function useHealth() {
    return useQuery({
        queryKey: queryKeys.health,
        queryFn: ({ signal }) => api.health(signal),
        staleTime: 30_000,
        retry: false,
    })
}

export function useReadiness() {
    return useQuery({
        queryKey: queryKeys.readiness,
        queryFn: ({ signal }) => api.readiness(signal),
        staleTime: 30_000,
        retry: false,
    })
}

export function useAssets() {
    return useQuery({
        queryKey: queryKeys.assets,
        queryFn: ({ signal }) => api.assets(signal),
        staleTime: 300_000,
        retry: false,
    })
}

export function useAsset(symbol: string) {
    return useQuery({
        queryKey: queryKeys.asset(symbol),
        queryFn: ({ signal }) =>
            api.asset(symbol, signal),
        enabled: symbol.trim().length > 0,
        staleTime: 300_000,
        retry: false,
    })
}
