import { useMutation } from '@tanstack/react-query'

import { api } from '../api/services'
import type { SimulationRequest } from '../api/types'

export function useSimulation() {
    return useMutation({
        mutationKey: ['simulation'],

        mutationFn: (request: SimulationRequest) =>
            api.simulation(request),

        retry: false,
    })
}
