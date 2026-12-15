import { useState } from 'react'
import type { Asset } from '../../api/types'

interface AssetSelectorProps {
    assets: Asset[]
    selected: string[]
    onChange: (symbols: string[]) => void
    disabled?: boolean
    maxAssets?: number
}

export default function AssetSelector({
    assets,
    selected,
    onChange,
    disabled = false,
    maxAssets = 15,
}: AssetSelectorProps) {
    const [search, setSearch] = useState('')

    const filtered = assets.filter((asset) =>
        `${asset.symbol} ${asset.name}`
            .toLowerCase()
            .includes(search.trim().toLowerCase()),
    )

    function toggle(symbol: string) {
        if (selected.includes(symbol)) {
            onChange(selected.filter((item) => item !== symbol))
        } else if (selected.length < maxAssets) {
            onChange([...selected, symbol])
        }
    }

    return (
        <fieldset disabled={disabled} className="min-w-0">
            <legend className="mb-2 text-xs font-medium text-qs-muted">
                Assets ({selected.length}/{maxAssets})
            </legend>

            <div className="rounded-qs-md border border-qs-border bg-qs-background p-3">
                <div className="mb-3 flex flex-wrap gap-2">
                    {selected.map((symbol) => (
                        <button
                            key={symbol}
                            type="button"
                            onClick={() => toggle(symbol)}
                            aria-label={`Remove ${symbol}`}
                            className="rounded-qs-sm border border-qs-accent/40 bg-qs-accent/10 px-2 py-1 text-xs text-qs-accent"
                        >
                            {symbol} ×
                        </button>
                    ))}

                    {selected.length === 0 && (
                        <span className="text-xs text-qs-muted">
                            No assets selected
                        </span>
                    )}
                </div>

                <input
                    type="search"
                    aria-label="Search assets"
                    placeholder="Search symbol or company..."
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    className="mb-3 w-full rounded-qs-sm border border-qs-border bg-qs-surface px-3 py-2 text-sm text-qs-text"
                />

                <div className="max-h-40 space-y-1 overflow-y-auto">
                    {filtered.map((asset) => {
                        const checked = selected.includes(asset.symbol)

                        return (
                            <label
                                key={asset.symbol}
                                className="flex items-center gap-3 rounded-qs-sm px-2 py-2 hover:bg-qs-raised"
                            >
                                <input
                                    type="checkbox"
                                    checked={checked}
                                    disabled={
                                        disabled ||
                                        (!checked && selected.length >= maxAssets)
                                    }
                                    onChange={() => toggle(asset.symbol)}
                                    className="accent-qs-accent"
                                />

                                <span className="text-sm font-medium text-qs-text">
                                    {asset.symbol}
                                </span>

                                <span className="truncate text-xs text-qs-muted">
                                    {asset.name}
                                </span>
                            </label>
                        )
                    })}

                    {filtered.length === 0 && (
                        <p className="p-2 text-xs text-qs-muted">
                            No matching assets
                        </p>
                    )}
                </div>
            </div>
        </fieldset>
    )
}
