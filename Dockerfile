FROM node:24-bookworm-slim AS dashboard
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit
COPY frontend/ ./
RUN VITE_DEMO=true npm run build

FROM python:3.12-slim-trixie
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
    QUANTSCOPE_ENVIRONMENT=production QUANTSCOPE_API_DOCS_ENABLED=false \
    QUANTSCOPE_API_CORS_ORIGINS="[]" QUANTSCOPE_API_MAX_SIMULATION_PATHS=1000 \
    QUANTSCOPE_API_MAX_CONCURRENT_CALCULATIONS=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends postgresql-common libgomp1 \
    && echo 'create_main_cluster = false' > /etc/postgresql-common/createcluster.conf \
    && apt-get install -y --no-install-recommends postgresql-17 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home demo
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir .
COPY alembic.ini ./
COPY migrations/ migrations/
COPY scripts/seed_demo.py scripts/
COPY deploy/ deploy/
COPY --from=dashboard /ui/dist frontend/dist/
USER demo
RUN sh deploy/start.sh prepare
EXPOSE 10000
CMD ["sh", "deploy/start.sh"]
