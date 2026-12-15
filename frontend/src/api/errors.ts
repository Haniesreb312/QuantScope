export interface ApiErrorDetail {
    location: Array<string | number>
    message: string
}

export class ApiError extends Error {
    readonly status: number
    readonly code: string
    readonly details: ApiErrorDetail[]

    constructor(
        message: string,
        status: number,
        code: string,
        details: ApiErrorDetail[] = [],
    ) {
        super(message)

        this.name = 'ApiError'
        this.status = status
        this.code = code
        this.details = details
    }
}

export function getErrorMessage(error: unknown): string {
    if (error instanceof ApiError) {
        switch (error.status) {
            case 0:
                return error.message

            case 404:
                return 'The requested historical data was not found.'

            case 422:
                return error.message

            case 429:
                return 'Another calculation is running. Please retry shortly.'

            case 503:
                return 'The historical data service is currently unavailable.'

            default:
                return error.status >= 500
                    ? 'The server could not complete the request.'
                    : error.message
        }
    }

    if (error instanceof Error) {
        return error.message
    }

    return 'An unexpected error occurred.'
}
