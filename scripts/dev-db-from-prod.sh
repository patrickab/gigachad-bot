#!/usr/bin/env bash
# Replace the dev database with a copy of production's, so the dev stack can try anything on real data.
# Reads production (pg_dump, no locks beyond a snapshot), never writes to it. Stops the dev stack while it restores.
# Usage: scripts/dev-db-from-prod.sh
set -euo pipefail

prod=gigachad-prod-postgres-1
dev=gigachad-dev-postgres-1
user="$(whoami)"

systemctl --user stop gigachad-bot-dev
trap 'systemctl --user start gigachad-bot-dev' EXIT
# The dev stack starts its Postgres container itself: start it for the restore.
docker start "$dev" >/dev/null

docker exec "$dev" psql -U "$user" -d postgres -qc "DROP DATABASE IF EXISTS gigachad WITH (FORCE)" -c "CREATE DATABASE gigachad"
docker exec "$prod" pg_dump -U "$user" -d gigachad -Fc | docker exec -i "$dev" pg_restore -U "$user" -d gigachad --no-owner --exit-on-error
docker exec "$dev" psql -U "$user" -d gigachad -tAc "select 'dev gigachad: ' || pg_size_pretty(pg_database_size('gigachad'))"
