#!/bin/sh
set -eu
export PATH="/usr/lib/postgresql/17/bin:$PATH"
dir=$(mktemp -d)
export QUANTSCOPE_DATABASE_URL="postgresql+psycopg://demo@/postgres?host=$dir"
start_database() {
    pg_ctl -D "$dir/db" -o "-h '' -k $dir -c shared_buffers=16MB -c max_connections=20" -w start
}

# Create only synthetic observations, once at image build time.
if [ "${1:-}" = prepare ]; then
    initdb -D "$dir/db" --locale=C --encoding=UTF8 --auth-local=peer --auth-host=reject
    start_database
    python -m alembic upgrade head
    python scripts/seed_demo.py
    pg_ctl -D "$dir/db" -m fast -w stop
    mv "$dir/db" /home/demo/template
    exit 0
fi

# Each instance gets a writable copy and a private Unix socket.
cp -R /home/demo/template "$dir/db"
chmod 700 "$dir/db"
start_database
exec python -m uvicorn deploy.web:app --host 0.0.0.0 --port "${PORT:-10000}" --workers 1
