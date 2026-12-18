import { assert } from 'vitest'
import { it } from 'vitest'
import { validateTrainingWindow, validateTransactionCosts, validateExecutionDelay } from './validation'

it('accepts the smallest rolling window and a typical trading year', () => {
    assert.equal(validateTrainingWindow('rolling', 2, 2), null)
    assert.equal(validateTrainingWindow('rolling', 252, 60), null)
})

it('applies the lookback cap only to rolling training', () => {
    assert.match(validateTrainingWindow('rolling', 60, 61) ?? '', /cannot exceed/)
    assert.equal(validateTrainingWindow('expanding', 60, 61), null)
})

it('requires whole training and lookback periods of at least two', () => {
    for (const n of [0, 1, 2.5, NaN, Infinity]) {
        assert.match(validateTrainingWindow('rolling', n, 2) ?? '', /Lookback/)
        assert.match(validateTrainingWindow('rolling', 252, n) ?? '', /Minimum training/)
    }
})

it('allows free trading and fractional basis points', () => {
    for (const n of [0, 0.5, 10]) assert.equal(validateTransactionCosts(n), null)
})

it('rejects negative and nonfinite costs', () => {
    for (const n of [-0.01, NaN, Infinity, -Infinity]) assert.ok(validateTransactionCosts(n))
})

it('allows delays from one to twenty trading periods', () => {
    for (const n of [1, 10, 20]) assert.equal(validateExecutionDelay(n), null)
})

it('rejects same-day execution, fractions and excessive delays', () => {
    for (const n of [-1, 0, 1.5, 21, NaN, Infinity]) assert.ok(validateExecutionDelay(n))
})
