const rawApiBaseUrl =
    import.meta.env.VITE_API_BASE_URL?.trim() ||
    (import.meta.env.PROD ? window.location.origin : 'http://127.0.0.1:8000')

const rawTimeout = Number(
    import.meta.env.VITE_API_TIMEOUT_MS || 120_000,
)

export const config = Object.freeze({
    apiBaseUrl: rawApiBaseUrl.replace(/\/+$/, ''),

    apiTimeoutMs:
        Number.isFinite(rawTimeout) && rawTimeout > 0
            ? rawTimeout
            : 120_000,
})
