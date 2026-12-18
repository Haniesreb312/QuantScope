import { assert } from 'vitest'
import { it } from 'vitest'
import {
    validateSimulationCount, validateHorizon, validateConfidence,
    validateSimulationSeed, parseSimulationSeed, validateCustomScenario,
} from './validation'

for (const [name, validate, limit] of [
    ['simulation count', validateSimulationCount, 10000],
    ['horizon', validateHorizon, 252],
] as const) {
    it(`accepts both inclusive endpoints for ${name}`, () => {
        for (const n of [1, 100, limit]) assert.equal(validate(n), null)
    })
    it(`rejects invalid integers and fractions for ${name}`, () => {
        for (const n of [-1, 0, 1.5, limit + 1, NaN, Infinity]) assert.ok(validate(n))
    })
}

it('requires confidence strictly between zero and one', () => {
    for (const n of [0.01, 0.95, 0.999]) assert.equal(validateConfidence(n), null)
    for (const n of [-1, 0, 1, 95, NaN, Infinity]) assert.ok(validateConfidence(n))
})

it('distinguishes an omitted seed from zero', () => {
    assert.equal(parseSimulationSeed('  '), null)
    assert.equal(parseSimulationSeed('0'), '0')
    assert.equal(parseSimulationSeed(' 00042 '), '42')
})

it('preserves exact seed digits beyond safe numeric precision', () => {
    for (const seed of ['9007199254740993', '18446744073709551615']) {
        assert.equal(validateSimulationSeed(seed), null)
        assert.equal(parseSimulationSeed(seed), seed)
    }
})

it('rejects unsupported seed syntax in both validation and parsing', () => {
    for (const seed of ['-1', '+2', '1.2', '1e3', '0x10', '1 2']) {
        assert.match(validateSimulationSeed(seed) ?? '', /non-negative integer/)
        assert.throws(() => parseSimulationSeed(seed), /non-negative integer/)
    }
})

it('rejects overflow and excessively long input', () => {
    assert.throws(() => parseSimulationSeed('18446744073709551616'), /64-bit/)
    assert.throws(() => parseSimulationSeed('9'.repeat(21)), /supported range/)
})

it('allows extreme drift and zero volatility at inclusive limits', () => {
    assert.equal(validateCustomScenario(-2, 0), null)
    assert.equal(validateCustomScenario(2, 5), null)
    assert.equal(validateCustomScenario(0, 1), null)
})

it('checks drift independently of volatility', () => {
    for (const n of [-2.01, 2.01, NaN, Infinity]) {
        assert.match(validateCustomScenario(n, 1) ?? '', /drift/)
    }
})

it('checks volatility independently of drift', () => {
    for (const n of [-0.01, 5.01, NaN, Infinity]) {
        assert.match(validateCustomScenario(0, n) ?? '', /Volatility/)
    }
})
