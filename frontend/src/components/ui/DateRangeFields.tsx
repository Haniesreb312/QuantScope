import { useId } from 'react'

interface DateRangeFieldsProps {
    start: string
    end: string
    onStartChange: (value: string) => void
    onEndChange: (value: string) => void
    disabled?: boolean
}

const inputClass =
    'mt-2 w-full min-w-0 rounded-qs-sm border border-qs-border bg-qs-background px-3 py-2.5 text-sm text-qs-text disabled:opacity-50'

export default function DateRangeFields({
    start,
    end,
    onStartChange,
    onEndChange,
    disabled = false,
}: DateRangeFieldsProps) {
    const startId = useId()
    const endId = useId()

    return (
        <div className="grid gap-3 sm:grid-cols-2">
            <div>
                <label
                    htmlFor={startId}
                    className="text-xs font-medium text-qs-muted"
                >
                    Start date (inclusive)
                </label>

                <input
                    id={startId}
                    type="date"
                    required
                    value={start}
                    disabled={disabled}
                    onChange={(event) =>
                        onStartChange(event.target.value)
                    }
                    className={inputClass}
                />
            </div>

            <div>
                <label
                    htmlFor={endId}
                    className="text-xs font-medium text-qs-muted"
                >
                    End date (exclusive)
                </label>

                <input
                    id={endId}
                    type="date"
                    required
                    value={end}
                    disabled={disabled}
                    onChange={(event) =>
                        onEndChange(event.target.value)
                    }
                    className={inputClass}
                />
            </div>
        </div>
    )
}
