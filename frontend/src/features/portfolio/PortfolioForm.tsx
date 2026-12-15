import { useState } from 'react'
import type { FormEvent } from 'react'

import type {
    Asset,
    PortfolioRequest,
} from '../../api/types'

import AssetSelector from '../../components/ui/AssetSelector'
import DateRangeFields from '../../components/ui/DateRangeFields'
import NumericField from '../../components/ui/NumericField'

import {
    validateAssetSelection,
    validateDateRange,
} from '../../lib/validation'

import {
    validateWeightConstraints,
    validateCustomWeights,
    validateInitialCapital,
} from './validation'

interface PortfolioFormProps {
    assets: Asset[]
    pending: boolean
    onSubmit: (request: PortfolioRequest) => void
}

type Method = PortfolioRequest['method']
type Strategy = PortfolioRequest['strategy']
type ReturnMethod =
    PortfolioRequest['expected_return_method']
type PriceField = PortfolioRequest['price_field']

const selectClass =
    'mt-2 w-full rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text'

export default function PortfolioForm({
    assets,
    pending,
    onSubmit,
}: PortfolioFormProps) {
    const [symbols, setSymbols] = useState([
        'SPY',
        'AAPL',
        'MSFT',
        'GLD',
        'TLT',
    ])

    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [method, setMethod] =
        useState<Method>('minimum_variance')

    const [strategy, setStrategy] =
        useState<Strategy>('constant_weight')

    const [returnMethod, setReturnMethod] =
        useState<ReturnMethod>('historical_mean')

    const [priceField, setPriceField] =
        useState<PriceField>('adjusted_close')

    const [capital, setCapital] = useState(100_000)
    const [minimum, setMinimum] = useState(0)
    const [maximum, setMaximum] = useState(60)
    const [riskFreeRate, setRiskFreeRate] = useState(0)
    const [targetReturn, setTargetReturn] = useState(10)
    const [exponentialSpan, setExponentialSpan] = useState(60)

    const [includeFrontier, setIncludeFrontier] =
        useState(true)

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

        const minWeight = minimum / 100
        const maxWeight = maximum / 100

        const error =
            validateAssetSelection(symbols) ||
            validateDateRange(start, end) ||
            validateInitialCapital(capital) ||
            validateWeightConstraints({
                minimum: minWeight,
                maximum: maxWeight,
                assetCount: symbols.length,
            })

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

        if (!Number.isFinite(riskFreeRate)) {
            setValidationError('Enter a valid risk-free rate.')
            return
        }

        if (
            returnMethod === 'exponential' &&
            (
                !Number.isInteger(exponentialSpan) ||
                exponentialSpan < 2
            )
        ) {
            setValidationError(
                'Exponential span must be an integer of at least 2.',
            )
            return
        }

        if (
            method === 'equal_weight' &&
            (
                1 / symbols.length < minWeight - 1e-8 ||
                1 / symbols.length > maxWeight + 1e-8
            )
        ) {
            setValidationError(
                'Equal allocation violates the weight constraints.',
            )
            return
        }

        const customWeights = Object.fromEntries(
            symbols.map((symbol) => [
                symbol,
                (weights[symbol] ?? 0) / 100,
            ]),
        )

        if (method === 'custom_weight') {
            const weightError = validateCustomWeights(
                symbols,
                customWeights,
                minWeight,
                maxWeight,
            )

            if (weightError) {
                setValidationError(weightError)
                return
            }
        }

        if (
            method === 'target_return' &&
            !Number.isFinite(targetReturn)
        ) {
            setValidationError(
                'Enter a valid target return.',
            )
            return
        }

        setValidationError(null)

        const request: PortfolioRequest = {
            symbols,
            start,
            end,

            method,
            strategy,
            price_field: priceField,

            initial_capital: capital,
            periods_per_year: 252,

            annual_risk_free_rate: riskFreeRate / 100,
            confidence_level: 0.95,

            expected_return_method: returnMethod,

            exponential_span:
                returnMethod === 'exponential'
                    ? exponentialSpan
                    : 60,

            constraints: {
                min_weight: minWeight,
                max_weight: maxWeight,
            },

            custom_weights:
                method === 'custom_weight'
                    ? customWeights
                    : null,

            target_return:
                method === 'target_return'
                    ? targetReturn / 100
                    : null,

            include_frontier: includeFrontier,
            frontier_points: 30,
        }

        onSubmit(request)
    }

    const totalWeight = symbols.reduce(
        (total, symbol) =>
            total + (weights[symbol] ?? 0),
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
                                Optimization method

                                <select
                                    value={method}
                                    onChange={(event) =>
                                        setMethod(event.target.value as Method)
                                    }
                                    className={selectClass}
                                >
                                    <option value="minimum_variance">
                                        Minimum variance
                                    </option>
                                    <option value="maximum_sharpe">
                                        Maximum Sharpe
                                    </option>
                                    <option value="equal_weight">
                                        Equal weight
                                    </option>
                                    <option value="custom_weight">
                                        Custom weights
                                    </option>
                                    <option value="target_return">
                                        Target return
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
                                label="Minimum weight (%)"
                                value={minimum}
                                onChange={setMinimum}
                                min={0}
                                max={100}
                            />

                            <NumericField
                                label="Maximum weight (%)"
                                value={maximum}
                                onChange={setMaximum}
                                min={0}
                                max={100}
                            />

                            <NumericField
                                label="Risk-free rate (%)"
                                value={riskFreeRate}
                                onChange={setRiskFreeRate}
                            />

                            <label className="text-xs text-qs-muted">
                                Expected returns

                                <select
                                    value={returnMethod}
                                    onChange={(event) =>
                                        setReturnMethod(
                                            event.target.value as ReturnMethod,
                                        )
                                    }
                                    className={selectClass}
                                >
                                    <option value="historical_mean">
                                        Historical mean
                                    </option>

                                    <option value="exponential">
                                        Exponential weighting
                                    </option>
                                </select>
                            </label>
                        </div>

                        {method === 'target_return' && (
                            <NumericField
                                label="Target annual return (%)"
                                value={targetReturn}
                                onChange={setTargetReturn}
                            />
                        )}

                        {returnMethod === 'exponential' && (
                            <NumericField
                                label="Exponential span"
                                value={exponentialSpan}
                                onChange={setExponentialSpan}
                                min={2}
                                step={1}
                            />
                        )}
                    </div>
                </div>

                {method === 'custom_weight' && (
                    <section className="mt-5 rounded-qs-md border border-qs-border bg-qs-background p-4">
                        <h3 className="font-medium">
                            Custom allocation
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

                <details className="mt-5 rounded-qs-md border border-qs-border p-4">
                    <summary className="cursor-pointer text-sm font-medium">
                        Advanced configuration
                    </summary>

                    <div className="mt-4 grid gap-3 sm:grid-cols-2">
                        <label className="text-xs text-qs-muted">
                            Portfolio strategy

                            <select
                                value={strategy}
                                onChange={(event) =>
                                    setStrategy(event.target.value as Strategy)
                                }
                                className={selectClass}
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
                            Price field

                            <select
                                value={priceField}
                                onChange={(event) =>
                                    setPriceField(
                                        event.target.value as PriceField,
                                    )
                                }
                                className={selectClass}
                            >
                                <option value="adjusted_close">
                                    Adjusted close
                                </option>

                                <option value="close">
                                    Raw close
                                </option>
                            </select>
                        </label>
                    </div>

                    <label className="mt-4 flex items-center gap-2 text-sm text-qs-muted">
                        <input
                            type="checkbox"
                            checked={includeFrontier}
                            onChange={(event) =>
                                setIncludeFrontier(event.target.checked)
                            }
                            className="accent-qs-accent"
                        />

                        Calculate efficient frontier
                    </label>
                </details>

                <p className="mt-4 text-xs leading-relaxed text-qs-muted">
                    Long-only allocation · In-sample optimization ·
                    252 trading periods · 95% confidence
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
                    {pending
                        ? 'Constructing portfolio...'
                        : 'Optimize portfolio'}
                </button>
            </fieldset>
        </form>
    )
}
