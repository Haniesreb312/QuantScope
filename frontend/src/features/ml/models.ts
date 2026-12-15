import type { ForecastRequest } from '../../api/types'

export type ForecastModel = ForecastRequest['model']

export const modelLabels: Record<ForecastModel, string> = {
    historical_volatility: 'Historical volatility',
    historical_mean: 'Historical mean',
    ewma: 'EWMA',
    ridge: 'Ridge regression',
    random_forest: 'Random forest',
    gradient_boosting: 'Gradient boosting',
}

export const forecastModels: ForecastModel[] = [
    'historical_volatility',
    'historical_mean',
    'ewma',
    'ridge',
    'random_forest',
    'gradient_boosting',
]

export const machineLearningModels = [
    'ridge',
    'random_forest',
    'gradient_boosting',
] as const

export function isMachineLearning(
    model: ForecastModel,
): boolean {
    return machineLearningModels.some(
        (candidate) => candidate === model,
    )
}

export function modelLabel(model: string): string {
    return (
        modelLabels[model as ForecastModel] ??
        model.replaceAll('_', ' ')
    )
}
