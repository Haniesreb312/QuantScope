#!/bin/sh
set -eu
export PATH="/usr/lib/postgresql/17/bin:$PATH"
# A private temporary socket and database per demo instance. No external credentials.
dir=$(mktemp -d)
export QUANTSCOPE_DATABASE_URL="postgresql+psycopg://demo@/postgres?host=$dir"
initdb -D "$dir/db" --locale=C --encoding=UTF8 --auth-local=peer --auth-host=reject
pg_ctl -D "$dir/db" -o "-h '' -k $dir -c shared_buffers=16MB -c max_connections=20" -w start
python -m alembic upgrade head
python scripts/seed_demo.py
exec python -m uvicorn deploy.web:app --host 0.0.0.0 --port "${PORT:-10000}" --workers 1
