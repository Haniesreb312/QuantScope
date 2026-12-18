import { assert } from 'vitest'
import { it } from 'vitest'
import { forecastModels, isMachineLearning, modelLabel, modelLabels } from './models'

it('offers every labeled forecast model exactly once', () => {
    assert.deepEqual([...forecastModels].sort(), Object.keys(modelLabels).sort())
})

it('separates statistical forecasts from machine learning models', () => {
    for (const model of ['historical_mean', 'historical_volatility', 'ewma'] as const) {
        assert.equal(isMachineLearning(model), false)
    }
    for (const model of ['ridge', 'random_forest', 'gradient_boosting'] as const) {
        assert.equal(isMachineLearning(model), true)
    }
})

it('formats known labels and provides readable names for new models', () => {
    assert.equal(modelLabel('ewma'), 'EWMA')
    assert.equal(modelLabel('ridge'), 'Ridge regression')
    assert.equal(modelLabel('new_risk_model'), 'new risk model')
})
