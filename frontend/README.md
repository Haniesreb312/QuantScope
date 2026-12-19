# QuantScope frontend

Run these commands from this directory using Node.js 24.

```sh
npm ci
npm run dev
```

Development requests default to http://127.0.0.1:8000. Production builds default to the browser's origin. Set VITE_API_BASE_URL at build time for a separate API origin. Values exposed through Vite must be public. The demo image sets VITE_DEMO=true to label synthetic data and limit the simulation form to 1,000 paths.

## Verify the client

```sh
npm run lint
npm test
npm run build
```

The build runs TypeScript checks first. Component tests use jsdom and mock network calls. Vitest runs one file at a time to reduce peak memory.

## Update the API contract

The generator has its own lockfile and TypeScript version. Update the [OpenAPI document](../docs/openapi.json) from the backend before regenerating.

```sh
npm --prefix tools/api-generator ci
npm run generate:api
git diff -- src/api/generated.ts
```
