import type { SimulationRequest } from '../../api/types'

interface ScenarioOption {
    value: SimulationRequest['scenario']
    label: string
    description: string
}

export const scenarioOptions: ScenarioOption[] = [
    {
        value: 'baseline',
        label: 'Baseline',
        description:
            'Simulation using the historical calibration assumptions.',
    },
    {
        value: 'bull_market',
        label: 'Bull market',
        description:
            'Hypothetical favorable market conditions.',
    },
    {
        value: 'bear_market',
        label: 'Bear market',
        description:
            'Hypothetical adverse market conditions.',
    },
    {
        value: 'high_volatility',
        label: 'High volatility',
        description:
            'Hypothetical conditions with increased uncertainty.',
    },
    {
        value: 'severe_stress',
        label: 'Severe stress',
        description:
            'Hypothetical severe adverse market conditions.',
    },
]
