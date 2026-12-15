import { useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import type { Data, Layout } from 'plotly.js'

import type {
    Asset,
    ForecastRequest,
    ForecastResponse,
} from '../../api/types'

import { useForecast } from '../../hooks/useML'
import { validateDateRange } from '../../lib/validation'

import {
    formatPercent,
    formatInteger,
    formatDate,
} from '../../lib/format'

import {
    forecastModels,
    modelLabel,
    isMachineLearning,
} from './models'

import Panel from '../../components/ui/Panel'
import MetricCard from '../../components/ui/MetricCard'
import NumericField from '../../components/ui/NumericField'
import DateRangeFields from '../../components/ui/DateRangeFields'

import FinancialChart from '../../components/charts/FinancialChart'

import LoadingState from '../../components/feedback/LoadingState'
import ErrorState from '../../components/feedback/ErrorState'
import EmptyState from '../../components/feedback/EmptyState'

interface ForecastWorkspaceProps {
    assets: Asset[]
}

const inputClass =
    'mt-2 w-full rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text'

const chartLayout: Partial<Layout> = {
    xaxis: {
        title: { text: 'Annualized forecast volatility' },
        tickformat: '.1%',
    },
    yaxis: {
        automargin: true,
        autorange: 'reversed',
    },
    showlegend: false,
    hovermode: 'closest',
    margin: { l: 150, r: 25, t: 20, b: 65 },
}

function ForecastComparison({
    result,
}: {
    result: ForecastResponse
}) {
    const data = useMemo<Data[]>(() => {
        const entries = [
            {
                label: `Selected: ${modelLabel(result.model)}`,
                value: result.forecast_volatility,
                color: '#38e0b4',
            },
            ...Object.entries(result.baseline_forecasts).map(
                ([model, value]) => ({
                    label: modelLabel(model),
                    value,
                    color: '#598bfa',
                }),
            ),
        ]

        return [
            {
                type: 'bar',
                orientation: 'h',
                x: entries.map((entry) => entry.value),
                y: entries.map((entry) => entry.label),
                marker: {
                    color: entries.map((entry) => entry.color),
                },
                hovertemplate:
                    '%{y}: %{x:.2%}<extra></extra>',
            },
        ]
    }, [result])

    return (
        <FinancialChart
            data={data}
            layout={chartLayout}
            height={320}
            ariaLabel="Selected volatility forecast compared with statistical baseline forecasts"
        />
    )
}

export default function ForecastWorkspace({
    assets,
}: ForecastWorkspaceProps) {
    const forecast = useForecast()

    const [symbol, setSymbol] = useState('SPY')
    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [model, setModel] =
        useState<ForecastRequest['model']>('ridge')

    const [horizon, setHorizon] = useState(21)
    const [trainingWindow, setTrainingWindow] = useState(504)
    const [decay, setDecay] = useState(0.94)

    const [priceField, setPriceField] =
        useState<ForecastRequest['price_field']>(
            'adjusted_close',
        )

    const [validationError, setValidationError] =
        useState<string | null>(null)

    function handleSubmit(
        event: FormEvent<HTMLFormElement>,
    ) {
        event.preventDefault()

        if (forecast.isPending) return

        const dateError = validateDateRange(start, end)

        if (dateError) {
            setValidationError(dateError)
            return
        }

        if (!assets.some((asset) => asset.symbol === symbol)) {
            setValidationError('Select an available instrument.')
            return
        }

        if (
            !Number.isInteger(horizon) ||
            horizon < 1 ||
            horizon > 252
        ) {
            setValidationError(
                'Forecast horizon must be between 1 and 252.',
            )
            return
        }

        if (
            !Number.isInteger(trainingWindow) ||
            trainingWindow < 126 ||
            trainingWindow > 5000
        ) {
            setValidationError(
                'Training window must be between 126 and 5,000.',
            )
            return
        }

        if (!Number.isFinite(decay) || decay <= 0 || decay >= 1) {
            setValidationError(
                'EWMA decay must be greater than 0 and less than 1.',
            )
            return
        }

        setValidationError(null)

        forecast.mutate({
            symbol,
            start,
            end,
            model,
            forecast_horizon: horizon,
            periods_per_year: 252,
            feature_windows: [5, 10, 21, 63],
            training_window: trainingWindow,
            ewma_decay: decay,
            random_seed: 42,
            price_field: priceField,
        })
    }

    const result = forecast.data

    return (
        <>
            <Panel
                title="Forecast configuration"
                description="Estimate annualized volatility from a historical forecast origin."
            >
                <form onSubmit={handleSubmit}>
                    <fieldset disabled={forecast.isPending}>
                        <div className="grid gap-4 lg:grid-cols-2">
                            <label className="text-xs text-qs-muted">
                                Instrument

                                <select
                                    value={symbol}
                                    onChange={(event) =>
                                        setSymbol(event.target.value)
                                    }
                                    className={inputClass}
                                >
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

                            <label className="text-xs text-qs-muted">
                                Forecasting model

                                <select
                                    value={model}
                                    onChange={(event) =>
                                        setModel(
                                            event.target.value as ForecastRequest['model'],
                                        )
                                    }
                                    className={inputClass}
                                >
                                    {forecastModels.map((item) => (
                                        <option key={item} value={item}>
                                            {modelLabel(item)}
                                        </option>
                                    ))}
                                </select>
                            </label>

                            <DateRangeFields
                                start={start}
                                end={end}
                                onStartChange={setStart}
                                onEndChange={setEnd}
                            />

                            <NumericField
                                label="Forecast horizon (trading periods)"
                                value={horizon}
                                onChange={setHorizon}
                                min={1}
                                max={252}
                                step={1}
                            />

                            <NumericField
                                label="Training window (samples)"
                                value={trainingWindow}
                                onChange={setTrainingWindow}
                                min={126}
                                max={5000}
                                step={1}
                            />

                            <NumericField
                                label="EWMA decay"
                                value={decay}
                                onChange={setDecay}
                                min={0.001}
                                max={0.999}
                                step={0.001}
                            />

                            <label className="text-xs text-qs-muted">
                                Price field

                                <select
                                    value={priceField}
                                    onChange={(event) =>
                                        setPriceField(
                                            event.target.value as ForecastRequest['price_field'],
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
                        </div>

                        <p className="mt-4 text-xs text-qs-muted">
                            {isMachineLearning(model)
                                ? 'Machine learning estimator'
                                : 'Statistical baseline'}
                            {' · '}
                            Historical research only · Random seed 42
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
                            disabled={forecast.isPending || assets.length === 0}
                            className="mt-5 rounded-qs-sm bg-qs-accent px-5 py-3 text-sm font-semibold text-qs-background disabled:opacity-50"
                        >
                            {forecast.isPending
                                ? 'Calculating forecast...'
                                : 'Generate forecast'}
                        </button>
                    </fieldset>
                </form>
            </Panel>

            <div className="mt-5">
                {forecast.isPending ? (
                    <LoadingState message="Calculating historical volatility forecast..." />
                ) : forecast.isError ? (
                    <ErrorState error={forecast.error} />
                ) : !result ? (
                    <EmptyState
                        title="Ready for forecasting"
                        description="Select an instrument and model to generate a historical volatility estimate."
                    />
                ) : (
                    <>
                        <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised p-4 text-xs text-qs-muted">
                            Last completed forecast · {result.symbol}
                            {' · '}
                            {modelLabel(result.model)}
                            {' · '}
                            Origin: {formatDate(result.forecast_origin)}
                        </div>

                        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                            <MetricCard
                                label="Forecast volatility"
                                value={formatPercent(result.forecast_volatility)}
                                context="Annualized volatility estimate"
                            />

                            <MetricCard
                                label="Forecast horizon"
                                value={formatInteger(result.forecast_horizon)}
                                context="Trading periods"
                            />

                            <MetricCard
                                label="Forecast origin"
                                value={formatDate(result.forecast_origin)}
                                context="Historical as-of date"
                            />

                            <MetricCard
                                label="Training samples"
                                value={formatInteger(result.training_samples)}
                            />
                        </div>

                        <div className="mt-5">
                            <Panel
                                title="Forecast comparison"
                                description="Selected model estimate compared with statistical baselines. This is not a model accuracy ranking."
                            >
                                <ForecastComparison result={result} />
                            </Panel>
                        </div>

                        <div className="mt-5">
                            <Panel title="Forecast provenance">
                                <dl className="divide-y divide-qs-border">
                                    {[
                                        ['Model', modelLabel(result.model)],
                                        ['Historical start', formatDate(result.historical_start)],
                                        ['Historical end', formatDate(result.historical_end)],
                                        ['Training start', formatDate(result.training_start)],
                                        ['Training end', formatDate(result.training_end)],
                                        ['Training target end', formatDate(result.training_target_end)],
                                        ['Historical observations', formatInteger(result.historical_observations)],
                                        ['Training samples', formatInteger(result.training_samples)],
                                        ['Forecast type', result.live_forecast ? 'Live' : 'Historical'],
                                    ].map(([label, value]) => (
                                        <div
                                            key={label}
                                            className="flex flex-wrap justify-between gap-2 py-3 text-sm"
                                        >
                                            <dt className="text-qs-muted">{label}</dt>
                                            <dd className="font-medium">{value}</dd>
                                        </div>
                                    ))}
                                </dl>
                            </Panel>
                        </div>
                    </>
                )}
            </div>
        </>
    )
}
