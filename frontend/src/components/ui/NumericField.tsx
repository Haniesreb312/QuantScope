import { useId } from 'react'

interface NumericFieldProps {
    label: string
    value: number
    onChange: (value: number) => void
    min?: number
    max?: number
    step?: number | 'any'
    disabled?: boolean
}

export default function NumericField({
    label,
    value,
    onChange,
    min,
    max,
    step = 'any',
    disabled = false,
}: NumericFieldProps) {
    const id = useId()

    return (
        <div className="min-w-0">
            <label
                htmlFor={id}
                className="text-xs font-medium text-qs-muted"
            >
                {label}
            </label>

            <input
                id={id}
                type="number"
                required
                value={Number.isFinite(value) ? value : ''}
                min={min}
                max={max}
                step={step}
                disabled={disabled}
                onChange={(event) =>
                    onChange(event.target.valueAsNumber)
                }
                className="mt-2 w-full min-w-0 rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text disabled:opacity-50"
            />
        </div>
    )
}
