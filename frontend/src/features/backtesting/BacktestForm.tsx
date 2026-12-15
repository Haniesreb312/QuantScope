import { useState } from 'react'
import type { FormEvent } from 'react'

import type {
    Asset,
    BacktestRequest,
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
    validateWeightConstraints,
    validateCustomWeights,
} from '../portfolio/validation'

import {
    validateTrainingWindow,
    validateTransactionCosts,
    validateExecutionDelay,
} from './validation'

interface BacktestFormProps {
    assets: Asset[]
    pending: boolean
    onSubmit: (request: BacktestRequest) => void
}

type Method = BacktestRequest['method']
type WindowType = BacktestRequest['window_type']
type Frequency = BacktestRequest['rebalance_frequency']
type ReturnMethod = BacktestRequest['expected_return_method']
type PriceField = BacktestRequest['price_field']
type FallbackPolicy = BacktestRequest['fallback_policy']

const inputClass =
    'mt-2 w-full min-w-0 rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text disabled:opacity-50'

export default function BacktestForm({
    assets,
    pending,
    onSubmit,
}: BacktestFormProps) {
    const [symbols, setSymbols] = useState([
        'AAPL', 'MSFT', 'GLD', 'TLT',
    ])

    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [method, setMethod] =
        useState<Method>('equal_weight')

    const [windowType, setWindowType] =
        useState<WindowType>('rolling')

    const [frequency, setFrequency] =
        useState<Frequency>('monthly')

    const [returnMethod, setReturnMethod] =
        useState<ReturnMethod>('historical_mean')

    const [priceField, setPriceField] =
        useState<PriceField>('adjusted_close')

    const [fallbackPolicy, setFallbackPolicy] =
        useState<FallbackPolicy>('raise')

    const [benchmark, setBenchmark] = useState('SPY')

    const [capital, setCapital] = useState(100_000)
    const [lookback, setLookback] = useState(252)
    const [minimumTraining, setMinimumTraining] = useState(60)
    const [transactionCost, setTransactionCost] = useState(10)
    const [executionDelay, setExecutionDelay] = useState(1)

    const [minimum, setMinimum] = useState(0)
    const [maximum, setMaximum] = useState(50)
    const [riskFreeRate, setRiskFreeRate] = useState(2)
    const [targetReturn, setTargetReturn] = useState(10)
    const [exponentialSpan, setExponentialSpan] = useState(60)

    const [chargeInitial, setChargeInitial] = useState(true)
    const [includeDetails, setIncludeDetails] = useState(true)

    const [weights, setWeights] =
        useState<Record<string, number>>({
            AAPL: 25,
            MSFT: 25,
            GLD: 25,
            TLT: 25,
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
            validateTrainingWindow(
                windowType,
                lookback,
                minimumTraining,
            ) ||
            validateTransactionCosts(transactionCost) ||
            validateExecutionDelay(executionDelay) ||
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

        if (
            benchmark &&
            !assets.some((asset) => asset.symbol === benchmark)
        ) {
            setValidationError(
                'Select an available benchmark instrument.',
            )
            return
        }

        if (!Number.isFinite(riskFreeRate)) {
            setValidationError('Enter a valid risk-free rate.')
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
            setValidationError('Enter a valid target return.')
            return
        }

        setValidationError(null)

        const request: BacktestRequest = {
            symbols,
            start,
            end,

            method,
            initial_capital: capital,

            window_type: windowType,
            lookback,
            min_training_observations: minimumTraining,

            rebalance_frequency: frequency,
            transaction_cost_bps: transactionCost,
            charge_initial_allocation: chargeInitial,
            execution_delay: executionDelay,

            periods_per_year: 252,
            annual_risk_free_rate: riskFreeRate / 100,
            confidence_level: 0.95,

            constraints: {
                min_weight: minWeight,
                max_weight: maxWeight,
            },

            expected_return_method: returnMethod,
            exponential_span:
                returnMethod === 'exponential'
                    ? exponentialSpan
                    : 60,

            target_return:
                method === 'target_return'
                    ? targetReturn / 100
                    : null,

            custom_weights:
                method === 'custom_weight'
                    ? customWeights
                    : null,

            price_field: priceField,
            include_details: includeDetails,

            benchmark_symbol: benchmark || null,

            fallback_policy:
                method === 'maximum_sharpe'
                    ? fallbackPolicy
                    : 'raise',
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
                                Allocation method

                                <select
                                    value={method}
                                    onChange={(event) =>
                                        setMethod(event.target.value as Method)
                                    }
                                    className={inputClass}
                                >
                                    <option value="equal_weight">
                                        Equal weight
                                    </option>
                                    <option value="custom_weight">
                                        Custom weights
                                    </option>
                                    <option value="minimum_variance">
                                        Minimum variance
                                    </option>
                                    <option value="maximum_sharpe">
                                        Maximum Sharpe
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

                            <label className="text-xs text-qs-muted">
                                Training window

                                <select
                                    value={windowType}
                                    onChange={(event) =>
                                        setWindowType(
                                            event.target.value as WindowType,
                                        )
                                    }
                                    className={inputClass}
                                >
                                    <option value="rolling">Rolling</option>
                                    <option value="expanding">Expanding</option>
                                </select>
                            </label>

                            <label className="text-xs text-qs-muted">
                                Rebalancing frequency

                                <select
                                    value={frequency}
                                    onChange={(event) =>
                                        setFrequency(
                                            event.target.value as Frequency,
                                        )
                                    }
                                    className={inputClass}
                                >
                                    <option value="daily">Daily</option>
                                    <option value="weekly">Weekly</option>
                                    <option value="monthly">Monthly</option>
                                    <option value="quarterly">Quarterly</option>
                                    <option value="yearly">Yearly</option>
                                    <option value="never">
                                        Never (buy and hold)
                                    </option>
                                </select>
                            </label>

                            <NumericField
                                label="Lookback (trading periods)"
                                value={lookback}
                                onChange={setLookback}
                                min={2}
                                step={1}
                            />

                            <NumericField
                                label="Minimum training observations"
                                value={minimumTraining}
                                onChange={setMinimumTraining}
                                min={2}
                                step={1}
                            />

                            <NumericField
                                label="Transaction cost (bps)"
                                value={transactionCost}
                                onChange={setTransactionCost}
                                min={0}
                            />

                            <NumericField
                                label="Execution delay (trading periods)"
                                value={executionDelay}
                                onChange={setExecutionDelay}
                                min={1}
                                max={20}
                                step={1}
                            />

                            <label className="text-xs text-qs-muted">
                                Benchmark

                                <select
                                    value={benchmark}
                                    onChange={(event) =>
                                        setBenchmark(event.target.value)
                                    }
                                    className={inputClass}
                                >
                                    <option value="">No benchmark</option>

                                    {assets.map((asset) => (
                                        <option
                                            key={asset.symbol}
                                            value={asset.symbol}
                                        >
                                            {asset.symbol} — {asset.name}
                                        </option>
                                    ))}
                                </select>
                            </label>

                            <NumericField
                                label="Risk-free rate (%)"
                                value={riskFreeRate}
                                onChange={setRiskFreeRate}
                            />
                        </div>

                        <p className="text-xs leading-relaxed text-qs-muted">
                            100 basis points equal 1%. Training observations
                            precede allocation execution.
                        </p>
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
                                    onChange={(value) =>
                                        setWeights((previous) => ({
                                            ...previous,
                                            [symbol]: value,
                                        }))
                                    }
                                    min={0}
                                    max={100}
                                />
                            ))}
                        </div>

                        <p className="mt-3 text-xs text-qs-muted">
                            Total allocation: {totalWeight.toFixed(2)}%
                        </p>
                    </section>
                )}

                {method === 'target_return' && (
                    <div className="mt-5">
                        <NumericField
                            label="Target annual return (%)"
                            value={targetReturn}
                            onChange={setTargetReturn}
                        />
                    </div>
                )}

                {method === 'maximum_sharpe' && (
                    <div className="mt-5">
                        <label className="text-xs text-qs-muted">
                            Optimization fallback policy

                            <select
                                value={fallbackPolicy}
                                onChange={(event) =>
                                    setFallbackPolicy(
                                        event.target.value as FallbackPolicy,
                                    )
                                }
                                className={inputClass}
                            >
                                <option value="raise">
                                    Stop on optimization failure
                                </option>

                                <option value="minimum_variance">
                                    Fall back to minimum variance
                                </option>
                            </select>
                        </label>

                        <p className="mt-2 text-xs text-qs-muted">
                            Fallback decisions are explicitly recorded
                            in historical evaluation results.
                        </p>
                    </div>
                )}

                <details className="mt-5 rounded-qs-md border border-qs-border p-4">
                    <summary className="cursor-pointer text-sm font-medium">
                        Advanced configuration
                    </summary>

                    <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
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

                        <label className="text-xs text-qs-muted">
                            Expected returns

                            <select
                                value={returnMethod}
                                onChange={(event) =>
                                    setReturnMethod(
                                        event.target.value as ReturnMethod,
                                    )
                                }
                                className={inputClass}
                            >
                                <option value="historical_mean">
                                    Historical mean
                                </option>

                                <option value="exponential">
                                    Exponential weighting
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
                                className={inputClass}
                            >
                                <option value="adjusted_close">
                                    Adjusted close
                                </option>
                                <option value="close">Raw close</option>
                            </select>
                        </label>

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

                    <div className="mt-4 space-y-3">
                        <label className="flex items-center gap-2 text-sm text-qs-muted">
                            <input
                                type="checkbox"
                                checked={chargeInitial}
                                onChange={(event) =>
                                    setChargeInitial(event.target.checked)
                                }
                                className="accent-qs-accent"
                            />

                            Charge initial allocation costs
                        </label>

                        <label className="flex items-center gap-2 text-sm text-qs-muted">
                            <input
                                type="checkbox"
                                checked={includeDetails}
                                onChange={(event) =>
                                    setIncludeDetails(event.target.checked)
                                }
                                className="accent-qs-accent"
                            />

                            Include detailed transactions and walk-forward results
                        </label>
                    </div>
                </details>

                <p className="mt-4 text-xs leading-relaxed text-qs-muted">
                    Chronological evaluation · Long-only allocation ·
                    252 trading periods per year · 95% confidence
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
                        ? 'Evaluating historical strategy...'
                        : 'Run backtest'}
                </button>
            </fieldset>
        </form>
    )
}
