import { config } from '../app/config'
import { ApiError } from './errors'
import type { ApiErrorDetail } from './errors'

export type QueryValue =
    | string
    | number
    | boolean
    | readonly (string | number)[]
    | null
    | undefined

export interface RequestOptions {
    method?: 'GET' | 'POST'
    query?: Record<string, QueryValue>
    body?: unknown
    signal?: AbortSignal
    timeoutMs?: number
}

function buildUrl(
    path: string,
    query?: Record<string, QueryValue>,
): string {
    const url = new URL(
        `${config.apiBaseUrl}${path}`,
    )

    if (query) {
        for (const [key, value] of Object.entries(query)) {
            if (value === undefined || value === null) {
                continue
            }

            if (Array.isArray(value)) {
                for (const item of value) {
                    url.searchParams.append(key, String(item))
                }
            } else {
                url.searchParams.set(key, String(value))
            }
        }
    }

    return url.toString()
}

function isRecord(
    value: unknown,
): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null
}

function parseDetails(
    value: unknown,
): ApiErrorDetail[] {
    if (!Array.isArray(value)) {
        return []
    }

    return value.flatMap((item) => {
        if (
            !isRecord(item) ||
            typeof item.message !== 'string'
        ) {
            return []
        }

        const location = Array.isArray(item.location)
            ? item.location.filter(
                (entry): entry is string | number =>
                    typeof entry === 'string' ||
                    typeof entry === 'number',
            )
            : []

        return [{
            location,
            message: item.message,
        }]
    })
}

async function parseApiError(
    response: Response,
): Promise<ApiError> {
    const fallbackMessage =
        `Request failed with status ${response.status}.`

    let payload: unknown

    try {
        payload = await response.json()
    } catch {
        return new ApiError(
            fallbackMessage,
            response.status,
            'HTTP_ERROR',
        )
    }

    if (
        isRecord(payload) &&
        isRecord(payload.error)
    ) {
        const error = payload.error

        return new ApiError(
            typeof error.message === 'string'
                ? error.message
                : fallbackMessage,

            response.status,

            typeof error.code === 'string'
                ? error.code
                : 'HTTP_ERROR',

            parseDetails(error.details),
        )
    }

    return new ApiError(
        fallbackMessage,
        response.status,
        'HTTP_ERROR',
    )
}

export async function apiRequest<T>(
    path: string,
    options: RequestOptions = {},
): Promise<T> {
    const controller = new AbortController()

    const timeoutMs =
        options.timeoutMs ?? config.apiTimeoutMs

    let timedOut = false

    const cancel = () => controller.abort()

    if (options.signal?.aborted) {
        controller.abort()
    } else {
        options.signal?.addEventListener(
            'abort',
            cancel,
            { once: true },
        )
    }

    const timeout = setTimeout(() => {
        timedOut = true
        controller.abort()
    }, timeoutMs)

    try {
        const headers = new Headers({
            Accept: 'application/json',
        })

        if (options.body !== undefined) {
            headers.set(
                'Content-Type',
                'application/json',
            )
        }

        const response = await fetch(
            buildUrl(path, options.query),
            {
                method: options.method ?? 'GET',
                headers,
                body:
                    options.body === undefined
                        ? undefined
                        : JSON.stringify(options.body),
                signal: controller.signal,
            },
        )

        if (!response.ok) {
            throw await parseApiError(response)
        }

        return (await response.json()) as T
    } catch (error) {
        if (error instanceof ApiError) {
            throw error
        }

        if (timedOut) {
            throw new ApiError(
                'The request timed out. Try a smaller calculation.',
                0,
                'REQUEST_TIMEOUT',
            )
        }

        if (controller.signal.aborted) {
            throw error
        }

        if (error instanceof SyntaxError) {
            throw new ApiError(
                'The server returned an invalid response.',
                0,
                'INVALID_RESPONSE',
            )
        }

        throw new ApiError(
            'Unable to connect to the QuantScope API.',
            0,
            'NETWORK_ERROR',
        )
    } finally {
        clearTimeout(timeout)

        options.signal?.removeEventListener(
            'abort',
            cancel,
        )
    }
}
