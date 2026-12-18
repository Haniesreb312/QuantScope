import { assert } from 'vitest'
import { it } from 'vitest'
import { scenarioOptions } from './scenarios'

it('offers each supported preset once', () => {
    assert.deepEqual(scenarioOptions.map(option => option.value).sort(), [
        'baseline', 'bear_market', 'bull_market', 'high_volatility', 'severe_stress',
    ])
})

it('provides a unique label and a description for every preset', () => {
    const labels = scenarioOptions.map(option => option.label.trim())
    assert.equal(new Set(labels).size, labels.length)
    assert.ok(labels.every(Boolean))
    assert.ok(scenarioOptions.every(option => option.description.trim()))
})
