import { useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import type { Data, Layout } from 'plotly.js'

import type {
    Asset,
    ImportanceRequest,
    ImportanceResponse,
} from '../../api/types'

import { useImportance } from '../../hooks/useML'
import { validateDateRange } from '../../lib/validation'

import {
    formatNumber,
    formatInteger,
    formatDate,
} from '../../lib/format'

import {
    machineLearningModels,
    modelLabel,
} from './models'

import Panel from '../../components/ui/Panel'
import MetricCard from '../../components/ui/MetricCard'
import NumericField from '../../components/ui/NumericField'
import DateRangeFields from '../../components/ui/DateRangeFields'

import FinancialChart from '../../components/charts/FinancialChart'

import LoadingState from '../../components/feedback/LoadingState'
import ErrorState from '../../components/feedback/ErrorState'
import EmptyState from '../../components/feedback/EmptyState'

interface ImportanceWorkspaceProps {
    assets: Asset[]
}

const inputClass =
    'mt-2 w-full rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text'

function ImportanceCharts({
    result,
}: {
    result: ImportanceResponse
}) {
    const permutationData = useMemo<Data[]>(() => {
        const rows = [...result.permutation_importance]
            .sort((a, b) => b.importance_mean - a.importance_mean)
            .slice(0, 15)

        return [
            {
                type: 'bar',
                orientation: 'h',

                x: rows.map((row) => row.importance_mean),
                y: rows.map((row) => row.feature),

                error_x: {
                    type: 'data',
                    array: rows.map((row) => row.importance_std),
                    visible: true,
                    color: '#a0aec0',
                },

                marker: {
                    color: rows.map((row) =>
                        row.importance_mean >= 0
                            ? '#38e0b4'
                            : '#f16b7b',
                    ),
                },

                hovertemplate:
                    '%{y}<br>RMSE change: %{x:.6f}<extra></extra>',
            },
        ]
    }, [result])

    const nativeData = useMemo<Data[]>(() => {
        const rows = [...(result.native_importance ?? [])]
            .sort(
                (a, b) =>
                    b.absolute_importance - a.absolute_importance,
            )
            .slice(0, 15)

        if (rows.length === 0) return []

        return [
            {
                type: 'bar',
                orientation: 'h',
                x: rows.map((row) => row.value),
                y: rows.map((row) => row.feature),
                marker: {
                    color: rows.map((row) =>
                        row.value >= 0 ? '#598bfa' : '#f16b7b',
                    ),
                },
                hovertemplate:
                    '%{y}<br>Native importance: %{x:.6f}<extra></extra>',
            },
        ]
    }, [result])

    const permutationLayout = useMemo<Partial<Layout>>(
        () => ({
            xaxis: {
                title: { text: 'Change in validation RMSE' },
                tickformat: '.4f',
                zeroline: true,
            },

            yaxis: {
                automargin: true,
                autorange: 'reversed',
            },

            margin: { l: 180, r: 35, t: 20, b: 65 },
            hovermode: 'closest',
            showlegend: false,
        }),
        [],
    )

    const nativeLayout = useMemo<Partial<Layout>>(
        () => ({
            ...permutationLayout,

            xaxis: {
                title: {
                    text:
                        result.model === 'ridge'
                            ? 'Standardized coefficient'
                            : 'Impurity importance',
                },
                tickformat: '.4f',
            },
        }),
        [permutationLayout, result.model],
    )

    return (
        <>
            <div className="mt-5">
                <Panel
                    title="Permutation feature importance"
                    description="Increase in validation RMSE after permuting each feature. Error bars represent variability across repetitions."
                >
                    <FinancialChart
                        data={permutationData}
                        layout={permutationLayout}
                        height={480}
                        ariaLabel="Permutation feature importance ranked by validation RMSE change"
                    />
                </Panel>
            </div>

            <div className="mt-5">
                <Panel
                    title="Native model importance"
                    description="Model-specific importance values. These are not directly comparable between different model families."
                >
                    {nativeData.length > 0 ? (
                        <FinancialChart
                            data={nativeData}
                            layout={nativeLayout}
                            height={480}
                            ariaLabel="Native model-specific feature importance"
                        />
                    ) : (
                        <EmptyState
                            title="Native importance unavailable"
                            description="The selected model did not return native importance values."
                        />
                    )}
                </Panel>
            </div>

            <div className="mt-5">
                <Panel title="Complete permutation importance results">
                    <div className="overflow-x-auto">
                        <table className="w-full whitespace-nowrap text-left text-sm">
                            <thead className="bg-qs-raised text-xs text-qs-muted">
                                <tr>
                                    {[
                                        'Feature',
                                        'Mean RMSE change',
                                        'Standard deviation',
                                        'Original RMSE',
                                        'Repeats',
                                    ].map((heading) => (
                                        <th
                                            key={heading}
                                            scope="col"
                                            className="p-3"
                                        >
                                            {heading}
                                        </th>
                                    ))}
                                </tr>
                            </thead>

                            <tbody className="divide-y divide-qs-border">
                                {[...result.permutation_importance]
                                    .sort(
                                        (a, b) =>
                                            b.importance_mean - a.importance_mean,
                                    )
                                    .map((row) => (
                                        <tr key={row.feature}>
                                            <th
                                                scope="row"
                                                className="p-3 font-medium"
                                            >
                                                {row.feature}
                                            </th>

                                            <td className="p-3 tabular-nums">
                                                {formatNumber(row.importance_mean, 6)}
                                            </td>

                                            <td className="p-3 tabular-nums">
                                                {formatNumber(row.importance_std, 6)}
                                            </td>

                                            <td className="p-3 tabular-nums">
                                                {formatNumber(row.original_rmse, 6)}
                                            </td>

                                            <td className="p-3">
                                                {row.repeats}
                                            </td>
                                        </tr>
                                    ))}
                            </tbody>
                        </table>
                    </div>
                </Panel>
            </div>
        </>
    )
}

export default function ImportanceWorkspace({
    assets,
}: ImportanceWorkspaceProps) {
    const importance = useImportance()

    const [symbol, setSymbol] = useState('SPY')
    const [start, setStart] = useState('2020-01-02')
    const [end, setEnd] = useState('2025-01-01')

    const [model, setModel] =
        useState<ImportanceRequest['model']>('ridge')

    const [horizon, setHorizon] =
        useState<ImportanceRequest['forecast_horizon']>(21)

    const [window, setWindow] = useState(504)
    const [repeats, setRepeats] = useState(3)

    const [validationError, setValidationError] =
        useState<string | null>(null)

    function handleSubmit(
        event: FormEvent<HTMLFormElement>,
    ) {
        event.preventDefault()

        if (importance.isPending) return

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
            !Number.isInteger(window) ||
            window < 126 ||
            window > 1008
        ) {
            setValidationError(
                'Training window must be between 126 and 1,008.',
            )
            return
        }

        if (
            !Number.isInteger(repeats) ||
            repeats < 1 ||
            repeats > 5
        ) {
            setValidationError(
                'Permutation repetitions must be between 1 and 5.',
            )
            return
        }

        setValidationError(null)

        importance.mutate({
            symbol,
            start,
            end,
            model,
            forecast_horizon: horizon,
            training_window: window,
            repeats,
            random_seed: 42,
            price_field: 'adjusted_close',
        })
    }

    const result = importance.data

    return (
        <>
            <Panel
                title="Interpretation configuration"
                description="Inspect feature importance using a model fitted before the validation partition."
            >
                <form onSubmit={handleSubmit}>
                    <fieldset disabled={importance.isPending}>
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
                                Machine learning model

                                <select
                                    value={model}
                                    onChange={(event) =>
                                        setModel(
                                            event.target.value as ImportanceRequest['model'],
                                        )
                                    }
                                    className={inputClass}
                                >
                                    {machineLearningModels.map((item) => (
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

                            <label className="text-xs text-qs-muted">
                                Forecast horizon

                                <select
                                    value={horizon}
                                    onChange={(event) =>
                                        setHorizon(
                                            Number(event.target.value) as ImportanceRequest['forecast_horizon'],
                                        )
                                    }
                                    className={inputClass}
                                >
                                    <option value={5}>5 periods</option>
                                    <option value={21}>21 periods</option>
                                    <option value={63}>63 periods</option>
                                </select>
                            </label>

                            <NumericField
                                label="Training samples"
                                value={window}
                                onChange={setWindow}
                                min={126}
                                max={1008}
                                step={1}
                            />

                            <NumericField
                                label="Permutation repeats"
                                value={repeats}
                                onChange={setRepeats}
                                min={1}
                                max={5}
                                step={1}
                            />
                        </div>

                        <p className="mt-4 text-xs text-qs-muted">
                            Adjusted close · Validation partition · Seed 42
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
                                importance.isPending || assets.length === 0
                            }
                            className="mt-5 rounded-qs-sm bg-qs-accent px-5 py-3 text-sm font-semibold text-qs-background disabled:opacity-50"
                        >
                            {importance.isPending
                                ? 'Calculating importance...'
                                : 'Analyze feature importance'}
                        </button>
                    </fieldset>
                </form>
            </Panel>

            <div className="mt-5">
                {importance.isPending ? (
                    <LoadingState message="Evaluating model feature importance..." />
                ) : importance.isError ? (
                    <ErrorState error={importance.error} />
                ) : !result ? (
                    <EmptyState
                        title="Ready for interpretation"
                        description="Select a machine learning model to inspect feature importance."
                    />
                ) : (
                    <>
                        <div className="mb-5 rounded-qs-md border border-qs-border bg-qs-raised p-4 text-xs text-qs-muted">
                            Last completed interpretation
                            {' · '}
                            {result.symbol}
                            {' · '}
                            {modelLabel(result.model)}
                            {' · '}
                            Validation partition
                        </div>

                        <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
                            <MetricCard
                                label="Features"
                                value={formatInteger(result.feature_count)}
                            />

                            <MetricCard
                                label="Validation RMSE"
                                value={formatNumber(
                                    result.original_validation_rmse,
                                    6,
                                )}
                            />

                            <MetricCard
                                label="Training samples"
                                value={formatInteger(result.training_samples)}
                            />

                            <MetricCard
                                label="Validation samples"
                                value={formatInteger(result.validation_samples)}
                            />
                        </div>

                        <ImportanceCharts result={result} />

                        <div className="mt-5">
                            <Panel title="Interpretation provenance">
                                <dl className="divide-y divide-qs-border">
                                    {[
                                        ['Training start', formatDate(result.training_start)],
                                        ['Training end', formatDate(result.training_end)],
                                        ['Training target end', formatDate(result.training_target_end)],
                                        ['Validation start', formatDate(result.validation_start)],
                                        ['Validation end', formatDate(result.validation_end)],
                                        ['Training policy', result.training_policy.replaceAll('_', ' ')],
                                        ['Reserved test used', result.reserved_test_used ? 'Yes' : 'No'],
                                        ['Causal interpretation', result.causal_interpretation ? 'Yes' : 'No'],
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

                        <p className="mt-5 text-xs leading-relaxed text-qs-muted">
                            Feature importance describes model behavior,
                            not causal relationships. Correlated features
                            may share or obscure predictive information.
                        </p>
                    </>
                )}
            </div>
        </>
    )
}
