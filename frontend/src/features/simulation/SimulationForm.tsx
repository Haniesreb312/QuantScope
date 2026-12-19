import { useState } from 'react'
import type { FormEvent } from 'react'

import type {
    Asset,
    SimulationRequest,
} from '../../api/types'

import AssetSelector from '../../components/ui/AssetSelector'
import DateRangeFields from '../../components/ui/DateRangeFields'
import NumericField from '../../components/ui/NumericField'

import {
    validateAssetSelection,
    validateDateRange,
} from '../../lib/validation'

import {
    validateInitialCapital,
    validateCustomWeights,
} from '../portfolio/validation'

import {
    validateSimulationCount,
    validateHorizon,
    validateConfidence,
    validateSimulationSeed,
    parseSimulationSeed,
    validateCustomScenario,
} from './validation'

import { scenarioOptions } from './scenarios'

interface SimulationFormProps {
    assets: Asset[]
    pending: boolean
    onSubmit: (request: SimulationRequest) => void
}

type Method = SimulationRequest['method']
type Strategy = SimulationRequest['strategy']
type Scenario = SimulationRequest['scenario'] | 'custom'
type PriceField = SimulationRequest['price_field']

const inputClass =
    'mt-2 w-full min-w-0 rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text disabled:opacity-50'

export default function SimulationForm({
    assets,
    pending,
    onSubmit,
}: SimulationFormProps) {
    const [symbols, setSymbols] = useState([
        'SPY', 'AAPL', 'MSFT', 'GLD', 'TLT',
    ])

    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [method, setMethod] = useState<Method>('gbm')

    const [strategy, setStrategy] =
        useState<Strategy>('constant_weight')

    const [scenario, setScenario] =
        useState<Scenario>('baseline')

    const [priceField, setPriceField] =
        useState<PriceField>('adjusted_close')

    const [capital, setCapital] = useState(100_000)
    const [paths, setPaths] = useState(1000)
    const [horizon, setHorizon] = useState(252)
    const [confidence, setConfidence] = useState(95)
    const [targetReturn, setTargetReturn] = useState(0)
    const [seed, setSeed] = useState('42')

    const [customName, setCustomName] =
        useState('Custom scenario')

    const [drift, setDrift] = useState(0)
    const [volatility, setVolatility] = useState(1)

    const [allocation, setAllocation] =
        useState<'equal' | 'custom'>('equal')

    const [weights, setWeights] =
        useState<Record<string, number>>({
            SPY: 20,
            AAPL: 20,
            MSFT: 20,
            GLD: 20,
            TLT: 20,
        })

    const [validationError, setValidationError] =
        useState<string | null>(null)

    function handleSubmit(
        event: FormEvent<HTMLFormElement>,
    ) {
        event.preventDefault()

        if (pending) return

        const error =
            validateAssetSelection(symbols) ||
            validateDateRange(start, end) ||
            validateInitialCapital(capital) ||
            validateSimulationCount(paths) ||
            validateHorizon(horizon) ||
            validateConfidence(confidence / 100) ||
            validateSimulationSeed(seed)

        if (error) {
            setValidationError(error)
            return
        }

        if (
            symbols.some(
                (symbol) =>
                    !assets.some((asset) => asset.symbol === symbol),
            )
        ) {
            setValidationError(
                'Select instruments available in the dataset.',
            )
            return
        }

        if (
            !Number.isFinite(targetReturn) ||
            targetReturn < -100
        ) {
            setValidationError(
                'Enter a valid target return of at least -100%.',
            )
            return
        }

        const customWeights = Object.fromEntries(
            symbols.map((symbol) => [
                symbol,
                (weights[symbol] ?? 0) / 100,
            ]),
        )

        if (allocation === 'custom') {
            const weightError = validateCustomWeights(
                symbols,
                customWeights,
                0,
                1,
            )

            if (weightError) {
                setValidationError(weightError)
                return
            }
        }

        if (scenario === 'custom') {
            const scenarioError = validateCustomScenario(
                drift / 100,
                volatility,
            )

            if (scenarioError) {
                setValidationError(scenarioError)
                return
            }

            if (!customName.trim()) {
                setValidationError('Enter a custom scenario name.')
                return
            }
        }

        setValidationError(null)

        const request: SimulationRequest = {
            symbols,
            start,
            end,

            method,
            strategy,
            price_field: priceField,

            num_simulations: paths,
            horizon,
            periods_per_year: 252,

            initial_capital: capital,
            confidence_level: confidence / 100,
            target_return: targetReturn / 100,

            seed: parseSimulationSeed(seed),

            batch_size: Math.min(250, paths),
            histogram_bins: 30,

            scenario:
                scenario === 'custom' ? 'baseline' : scenario,

            custom_scenario:
                scenario === 'custom'
                    ? {
                        name: customName.trim(),
                        description: 'User-defined hypothetical scenario.',
                        annual_log_drift_adjustment: drift / 100,
                        volatility_multiplier: volatility,
                    }
                    : null,

            weights:
                allocation === 'custom'
                    ? customWeights
                    : null,

            allocation: null,
        }

        onSubmit(request)
    }

    const totalWeight = symbols.reduce(
        (total, symbol) => total + (weights[symbol] ?? 0),
        0,
    )

    return (
        <form onSubmit={handleSubmit}>
            <fieldset disabled={pending}>
                <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
                    <AssetSelector
                        assets={assets}
                        selected={symbols}
                        onChange={setSymbols}
                        disabled={pending}
                    />

                    <div className="space-y-4">
                        <DateRangeFields
                            start={start}
                            end={end}
                            onStartChange={setStart}
                            onEndChange={setEnd}
                            disabled={pending}
                        />

                        <div className="grid gap-3 sm:grid-cols-2">
                            <label className="text-xs text-qs-muted">
                                Simulation model

                                <select
                                    value={method}
                                    onChange={(event) =>
                                        setMethod(event.target.value as Method)
                                    }
                                    className={inputClass}
                                >
                                    <option value="gbm">
                                        Geometric Brownian motion
                                    </option>
                                    <option value="historical_bootstrap">
                                        Historical bootstrap
                                    </option>
                                </select>
                            </label>

                            <NumericField
                                label="Initial capital (USD)"
                                value={capital}
                                onChange={setCapital}
                                min={0.01}
                            />

                            <NumericField
                                label="Simulation paths"
                                value={paths}
                                onChange={setPaths}
                                min={1}
                                max={import.meta.env.VITE_DEMO === 'true' ? 1000 : 10000}
                                step={1}
                            />

                            <NumericField
                                label="Horizon (trading periods)"
                                value={horizon}
                                onChange={setHorizon}
                                min={1}
                                max={252}
                                step={1}
                            />

                            <label className="text-xs text-qs-muted">
                                Market scenario

                                <select
                                    value={scenario}
                                    onChange={(event) =>
                                        setScenario(event.target.value as Scenario)
                                    }
                                    className={inputClass}
                                >
                                    {scenarioOptions.map((option) => (
                                        <option
                                            key={option.value}
                                            value={option.value}
                                        >
                                            {option.label}
                                        </option>
                                    ))}

                                    <option value="custom">
                                        Custom scenario
                                    </option>
                                </select>
                            </label>

                            <NumericField
                                label="Confidence level (%)"
                                value={confidence}
                                onChange={setConfidence}
                                min={0.01}
                                max={99.99}
                            />

                            <label className="text-xs text-qs-muted">
                                Random seed

                                <input
                                    type="text"
                                    inputMode="numeric"
                                    value={seed}
                                    onChange={(event) =>
                                        setSeed(event.target.value)
                                    }
                                    placeholder="Empty = random seed"
                                    className={inputClass}
                                />
                            </label>

                            <NumericField
                                label="Target total return (%)"
                                value={targetReturn}
                                onChange={setTargetReturn}
                                min={-100}
                            />
                        </div>

                        <p className="text-xs text-qs-muted">
                            Leave the seed empty to generate a random seed.
                            Reuse the effective seed and configuration to
                            reproduce a simulation.
                        </p>
                    </div>
                </div>

                {scenario === 'custom' && (
                    <section className="mt-5 rounded-qs-md border border-qs-border bg-qs-background p-4">
                        <h3 className="font-medium">
                            Custom scenario assumptions
                        </h3>

                        <div className="mt-4 grid gap-3 sm:grid-cols-3">
                            <label className="text-xs text-qs-muted">
                                Scenario name

                                <input
                                    type="text"
                                    required
                                    value={customName}
                                    onChange={(event) =>
                                        setCustomName(event.target.value)
                                    }
                                    className={inputClass}
                                />
                            </label>

                            <NumericField
                                label="Annual log-drift adjustment (%)"
                                value={drift}
                                onChange={setDrift}
                                min={-200}
                                max={200}
                            />

                            <NumericField
                                label="Volatility multiplier"
                                value={volatility}
                                onChange={setVolatility}
                                min={0}
                                max={5}
                            />
                        </div>
                    </section>
                )}

                <details className="mt-5 rounded-qs-md border border-qs-border p-4">
                    <summary className="cursor-pointer text-sm font-medium">
                        Advanced configuration
                    </summary>

                    <div className="mt-4 grid gap-3 sm:grid-cols-3">
                        <label className="text-xs text-qs-muted">
                            Portfolio strategy

                            <select
                                value={strategy}
                                onChange={(event) =>
                                    setStrategy(event.target.value as Strategy)
                                }
                                className={inputClass}
                            >
                                <option value="constant_weight">
                                    Constant weight
                                </option>
                                <option value="buy_and_hold">
                                    Buy and hold
                                </option>
                            </select>
                        </label>

                        <label className="text-xs text-qs-muted">
                            Allocation method

                            <select
                                value={allocation}
                                onChange={(event) =>
                                    setAllocation(
                                        event.target.value as 'equal' | 'custom',
                                    )
                                }
                                className={inputClass}
                            >
                                <option value="equal">Equal weight</option>
                                <option value="custom">Custom weights</option>
                            </select>
                        </label>

                        <label className="text-xs text-qs-muted">
                            Price field

                            <select
                                value={priceField}
                                onChange={(event) =>
                                    setPriceField(event.target.value as PriceField)
                                }
                                className={inputClass}
                            >
                                <option value="adjusted_close">
                                    Adjusted close
                                </option>
                                <option value="close">Raw close</option>
                            </select>
                        </label>
                    </div>
                </details>

                {allocation === 'custom' && (
                    <section className="mt-5 rounded-qs-md border border-qs-border bg-qs-background p-4">
                        <h3 className="font-medium">
                            Custom portfolio weights
                        </h3>

                        <div className="mt-4 grid gap-3 sm:grid-cols-3 xl:grid-cols-5">
                            {symbols.map((symbol) => (
                                <NumericField
                                    key={symbol}
                                    label={`${symbol} (%)`}
                                    value={weights[symbol] ?? 0}
                                    min={0}
                                    max={100}
                                    onChange={(value) =>
                                        setWeights((previous) => ({
                                            ...previous,
                                            [symbol]: value,
                                        }))
                                    }
                                />
                            ))}
                        </div>

                        <p className="mt-3 text-xs text-qs-muted">
                            Total allocation: {totalWeight.toFixed(2)}%
                        </p>
                    </section>
                )}

                <p className="mt-4 text-xs leading-relaxed text-qs-muted">
                    Historical calibration · Hypothetical simulation ·
                    252 trading periods per year · Long-only allocation
                </p>

                {validationError && (
                    <p
                        role="alert"
                        className="mt-4 text-sm text-qs-warning"
                    >
                        {validationError}
                    </p>
                )}

                <button
                    type="submit"
                    disabled={pending || assets.length === 0}
                    className="mt-5 w-full rounded-qs-sm bg-qs-accent px-5 py-3 text-sm font-semibold text-qs-background hover:brightness-110 disabled:opacity-50 sm:w-auto"
                >
                    {pending ? 'Running simulation...' : 'Run simulation'}
                </button>
            </fieldset>
        </form>
    )
}
