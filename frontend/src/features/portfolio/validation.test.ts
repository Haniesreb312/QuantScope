import { assert } from 'vitest'
import { it } from 'vitest'
import { validateWeightConstraints, validateCustomWeights, validateInitialCapital } from './validation'

function bounds(minimum: number, maximum: number, assetCount = 4) {
    return validateWeightConstraints({ minimum, maximum, assetCount })
}

it('allows exactly equal allocations and a single fully invested asset', () => {
    assert.equal(bounds(0.25, 0.25), null)
    assert.equal(bounds(1, 1, 1), null)
})

it('rejects invalid bounds before checking feasibility', () => {
    for (const [low, high] of [[-0.1, 1], [0, 1.1], [0.4, 0.3]]) {
        assert.match(bounds(low, high) ?? '', /Weights must satisfy/)
    }
    assert.match(bounds(NaN, 1) ?? '', /valid allocation/)
    assert.match(bounds(0, Infinity) ?? '', /valid allocation/)
    assert.match(bounds(0, 1, 0) ?? '', /at least one asset/)
})

it('distinguishes excessive floors from insufficient caps', () => {
    assert.match(bounds(0.26, 1) ?? '', /minimum weights exceed/)
    assert.match(bounds(0, 0.24) ?? '', /maximum weights cannot/)
})

it('allows floating point noise at the feasibility boundary', () => {
    assert.equal(bounds(0.25 + 1e-10, 1), null)
    assert.equal(bounds(0, 0.25 - 1e-10), null)
})

function allocation(weights: Record<string, number>) {
    return validateCustomWeights(['SPY', 'GLD'], weights, 0.2, 0.8)
}

it('accepts inclusive limits and tiny rounding differences', () => {
    assert.equal(allocation({ SPY: 0.2, GLD: 0.8 }), null)
    assert.equal(allocation({ SPY: 0.2, GLD: 0.800000001 }), null)
})

it('identifies missing and nonfinite weights by asset', () => {
    assert.equal(allocation({ SPY: 0.5 }), 'Enter a valid weight for GLD.')
    assert.equal(allocation({ SPY: NaN, GLD: 0.5 }), 'Enter a valid weight for SPY.')
})

it('rejects violations even when weights sum to one', () => {
    for (const SPY of [0.19, 0.81]) {
        assert.equal(allocation({ SPY, GLD: 1 - SPY }), 'SPY violates the allocation boundaries.')
    }
})

it('rejects underinvestment and overinvestment', () => {
    for (const GLD of [0.49, 0.51]) {
        assert.match(allocation({ SPY: 0.5, GLD }) ?? '', /sum to 100%/)
    }
})

it('requires positive finite capital', () => {
    for (const value of [0, -1, NaN, Infinity, -Infinity]) {
        assert.ok(validateInitialCapital(value))
    }
    assert.equal(validateInitialCapital(0.01), null)
})
