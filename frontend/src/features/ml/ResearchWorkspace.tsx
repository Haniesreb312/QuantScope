import { useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import type { Data, Layout } from 'plotly.js'

import type {
    Asset,
    ResearchRequest,
    ResearchResponse,
} from '../../api/types'

import { useResearch } from '../../hooks/useML'

import { validateDateRange } from '../../lib/validation'
import { matrixToSeries } from '../../lib/matrix'

import {
    formatNumber,
    formatPercent,
    formatInteger,
    formatDate,
} from '../../lib/format'

import { modelLabel } from './models'

import Panel from '../../components/ui/Panel'
import MetricCard from '../../components/ui/MetricCard'
import NumericField from '../../components/ui/NumericField'
import DateRangeFields from '../../components/ui/DateRangeFields'

import FinancialChart from '../../components/charts/FinancialChart'

import LoadingState from '../../components/feedback/LoadingState'
import ErrorState from '../../components/feedback/ErrorState'
import EmptyState from '../../components/feedback/EmptyState'

interface ResearchWorkspaceProps {
    assets: Asset[]
}

const inputClass =
    'mt-2 w-full rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text'

function displayValue(value: unknown): string {
    if (value === null || value === undefined) {
        return '—'
    }

    if (typeof value === 'number') {
        return Number.isInteger(value)
            ? String(value)
            : formatNumber(value, 6)
    }

    if (typeof value === 'boolean') {
        return value ? 'Yes' : 'No'
    }

    if (typeof value === 'string') {
        return value
    }

    return JSON.stringify(value) ?? '—'
}

function DiagnosticTable({
    rows,
    caption,
}: {
    rows: Record<string, unknown>[]
    caption: string
}) {
    const columns = useMemo(
        () => Array.from(
            new Set(rows.flatMap((row) => Object.keys(row))),
        ),
        [rows],
    )

    if (rows.length === 0) {
        return (
            <EmptyState
                title="No diagnostic records"
                description="No records were returned for this evaluation."
            />
        )
    }

    return (
        <div className="max-h-[420px] overflow-auto">
            <table className="w-full whitespace-nowrap text-left text-xs">
                <caption className="sr-only">{caption}</caption>

                <thead className="sticky top-0 bg-qs-raised text-qs-muted">
                    <tr>
                        {columns.map((column) => (
                            <th
                                key={column}
                                scope="col"
                                className="p-3 capitalize"
                            >
                                {column.replaceAll('_', ' ')}
                            </th>
                        ))}
                    </tr>
                </thead>

                <tbody className="divide-y divide-qs-border">
                    {rows.map((row, index) => (
                        <tr key={index}>
                            {columns.map((column) => (
                                <td
                                    key={column}
                                    className="p-3 tabular-nums"
                                >
                                    {displayValue(row[column])}
                                </td>
                            ))}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    )
}

const forecastLayout: Partial<Layout> = {
    xaxis: { type: 'date' },

    yaxis: {
        title: { text: 'Annualized volatility' },
        tickformat: '.1%',
    },

    hovermode: 'x unified',
    showlegend: true,

    margin: { l: 75, r: 25, t: 20, b: 90 },
}

function ResearchResults({
    result,
}: {
    result: ResearchResponse
}) {
    const summary = result.summary

    const data = useMemo<Data[]>(() => {
        const actual: Data[] = matrixToSeries(
            result.test_actual,
        ).map((series) => ({
            type: 'scatter',
            mode: 'lines',
            name: `Actual: ${series.name}`,
            x: series.x,
            y: series.y,
            line: { color: '#f1f5f9', width: 2.5 },
            connectgaps: false,
            hovertemplate:
                '%{y:.2%}<extra>%{fullData.name}</extra>',
        }))

        const forecasts: Data[] = matrixToSeries(
            result.test_forecasts,
        ).map((series) => ({
            type: 'scatter',
            mode: 'lines',
            name: series.name,
            x: series.x,
            y: series.y,
            line: { width: 1.6 },
            connectgaps: false,
            hovertemplate:
                '%{y:.2%}<extra>%{fullData.name}</extra>',
        }))

        return [...actual, ...forecasts]
    }, [result])

    return (
        <>
            <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised p-4 text-xs text-qs-muted">
                Last completed research experiment
                {' · '}
                {result.configuration.symbol}
                {' · '}
                {summary.forecast_horizon} trading periods
                {' · '}
                Reserved test: {formatDate(summary.test_start)}
                {' – '}
                {formatDate(summary.test_end)}
            </div>

            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                <MetricCard
                    label="Selected model"
                    value={modelLabel(summary.selected_model)}
                    context={`${summary.selected_policy} training policy`}
                />

                <MetricCard
                    label="Validation RMSE"
                    value={formatNumber(summary.validation_rmse, 6)}
                    context="Model selection criterion"
                />

                <MetricCard
                    label="Reserved test RMSE"
                    value={formatNumber(summary.test_rmse, 6)}
                    context="Historical out-of-sample evaluation"
                />

                <MetricCard
                    label="Relative test improvement"
                    value={formatPercent(
                        summary.relative_test_improvement,
                    )}
                    context="Compared with selected baseline"
                    tone={
                        summary.relative_test_improvement == null
                            ? 'neutral'
                            : summary.relative_test_improvement >= 0
                                ? 'positive'
                                : 'negative'
                    }
                />
            </div>

            <div className="mt-5 grid grid-cols-2 gap-3 xl:grid-cols-4">
                <MetricCard
                    label="Validation candidates"
                    value={formatInteger(summary.candidate_count)}
                />

                <MetricCard
                    label="Selected baseline"
                    value={modelLabel(summary.baseline_model)}
                    context={`${summary.baseline_policy} training policy`}
                />

                <MetricCard
                    label="Baseline test RMSE"
                    value={formatNumber(summary.baseline_test_rmse, 6)}
                />

                <MetricCard
                    label="Test observations"
                    value={formatInteger(summary.test_observations)}
                />
            </div>

            <div className="mt-5">
                <Panel
                    title="Reserved-period volatility forecasts"
                    description="Actual realized volatility and historical forecasts on the reserved test partition."
                >
                    {data.length > 0 ? (
                        <FinancialChart
                            data={data}
                            layout={forecastLayout}
                            height={420}
                            ariaLabel="Reserved-period realized volatility versus historical volatility forecasts"
                        />
                    ) : (
                        <EmptyState
                            title="No forecast series"
                            description="The experiment did not return forecast observations."
                        />
                    )}
                </Panel>
            </div>

            <div className="mt-5">
                <Panel
                    title="Validation model comparison"
                    description="Candidate models and training policies evaluated during model selection."
                >
                    <DiagnosticTable
                        rows={result.validation_candidates}
                        caption="Validation candidate comparison"
                    />
                </Panel>
            </div>

            <div className="mt-5">
                <Panel
                    title="Reserved test evaluation"
                    description="Independent historical test metrics returned by the research engine."
                >
                    <DiagnosticTable
                        rows={result.test_metrics}
                        caption="Reserved test model metrics"
                    />
                </Panel>
            </div>

            <div className="mt-5">
                <Panel
                    title="Chronological training history"
                    description="Inspect training windows and retraining decisions used during historical evaluation."
                >
                    <DiagnosticTable
                        rows={result.test_training_history}
                        caption="Historical model training history"
                    />
                </Panel>
            </div>

            <div className="mt-5 rounded-qs-md border border-qs-warning/30 bg-qs-warning/5 p-4">
                <h3 className="text-sm font-medium text-qs-warning">
                    Research limitations
                </h3>

                <p className="mt-2 text-xs leading-relaxed text-qs-muted">
                    Model selection is based on historical validation
                    RMSE. The reserved test partition is used to
                    evaluate historical generalization. A selected
                    machine learning model is not guaranteed to
                    outperform statistical baselines on unseen
                    future data.
                </p>
            </div>
        </>
    )
}

export default function ResearchWorkspace({
    assets,
}: ResearchWorkspaceProps) {
    const research = useResearch()

    const [symbol, setSymbol] = useState('SPY')
    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [horizon, setHorizon] =
        useState<ResearchRequest['forecast_horizon']>(21)

    const [retrainInterval, setRetrainInterval] =
        useState(21)

    const [trainingSamples, setTrainingSamples] =
        useState(504)

    const [priceField, setPriceField] =
        useState<ResearchRequest['price_field']>(
            'adjusted_close',
        )

    const [validationError, setValidationError] =
        useState<string | null>(null)

    function handleSubmit(
        event: FormEvent<HTMLFormElement>,
    ) {
        event.preventDefault()

        if (research.isPending) return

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
            !Number.isInteger(retrainInterval) ||
            retrainInterval < 21 ||
            retrainInterval > 126
        ) {
            setValidationError(
                'Retraining interval must be between 21 and 126.',
            )
            return
        }

        if (
            !Number.isInteger(trainingSamples) ||
            trainingSamples < 126 ||
            trainingSamples > 1008
        ) {
            setValidationError(
                'Rolling training samples must be between 126 and 1,008.',
            )
            return
        }

        setValidationError(null)

        research.mutate({
            symbol,
            start,
            end,
            forecast_horizon: horizon,
            price_field: priceField,
            retrain_interval: retrainInterval,
            rolling_train_samples: trainingSamples,
        })
    }

    return (
        <>
            <Panel
                title="Research experiment configuration"
                description="Compare forecasting models and training policies using chronological validation and reserved-period testing."
            >
                <form onSubmit={handleSubmit}>
                    <fieldset disabled={research.isPending}>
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
                                Forecast horizon

                                <select
                                    value={horizon}
                                    onChange={(event) =>
                                        setHorizon(
                                            Number(event.target.value) as ResearchRequest['forecast_horizon'],
                                        )
                                    }
                                    className={inputClass}
                                >
                                    <option value={5}>5 periods</option>
                                    <option value={21}>21 periods</option>
                                    <option value={63}>63 periods</option>
                                </select>
                            </label>

                            <DateRangeFields
                                start={start}
                                end={end}
                                onStartChange={setStart}
                                onEndChange={setEnd}
                            />

                            <NumericField
                                label="Retraining interval"
                                value={retrainInterval}
                                onChange={setRetrainInterval}
                                min={21}
                                max={126}
                                step={1}
                            />

                            <NumericField
                                label="Rolling training samples"
                                value={trainingSamples}
                                onChange={setTrainingSamples}
                                min={126}
                                max={1008}
                                step={1}
                            />

                            <label className="text-xs text-qs-muted">
                                Price field

                                <select
                                    value={priceField}
                                    onChange={(event) =>
                                        setPriceField(
                                            event.target.value as ResearchRequest['price_field'],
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

                        <p className="mt-4 text-xs leading-relaxed text-qs-muted">
                            This experiment fits multiple models and
                            compares fixed, expanding and rolling
                            training policies. It is computationally
                            more expensive than an individual forecast.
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
                            disabled={
                                research.isPending || assets.length === 0
                            }
                            className="mt-5 rounded-qs-sm bg-qs-accent px-5 py-3 text-sm font-semibold text-qs-background disabled:opacity-50"
                        >
                            {research.isPending
                                ? 'Running research experiment...'
                                : 'Run model research'}
                        </button>
                    </fieldset>
                </form>
            </Panel>

            <div className="mt-5">
                {research.isPending ? (
                    <LoadingState message="Evaluating forecasting models and chronological training policies..." />
                ) : research.isError ? (
                    <ErrorState error={research.error} />
                ) : !research.data ? (
                    <EmptyState
                        title="Ready for model research"
                        description="Configure a historical experiment to compare forecasting models and statistical baselines."
                    />
                ) : (
                    <ResearchResults result={research.data} />
                )}
            </div>
        </>
    )
}
