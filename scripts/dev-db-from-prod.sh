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
# The copy must not carry on what production's workspaces have pending: it would message and review the real threads.
# Production may still lack a column, the dev backend adds it when it starts: each is cleared on its own.
for pending in follow_up worktree_request; do
  docker exec "$dev" psql -U "$user" -d gigachad -v ON_ERROR_STOP=1 -qc \
    "DO \$\$ BEGIN UPDATE thread_workspaces SET $pending = NULL; EXCEPTION WHEN undefined_column THEN NULL; END \$\$"
done
# Production goes on using its spare threads, and the dev backend prepares none for the places production's users start in.
docker exec "$dev" psql -U "$user" -d gigachad -v ON_ERROR_STOP=1 -qc \
  "DO \$\$ BEGIN DELETE FROM agent_threads USING thread_spares spare WHERE spare.thread_id = agent_threads.thread_id; DELETE FROM thread_start_places; EXCEPTION WHEN undefined_table THEN NULL; END \$\$"
# Production runs its scheduled tasks itself: here they start paused, else every prompt would go out twice.
docker exec "$dev" psql -U "$user" -d gigachad -v ON_ERROR_STOP=1 -qc \
  "DO \$\$ BEGIN UPDATE scheduled_tasks SET enabled = false, next_run_at = NULL; EXCEPTION WHEN undefined_table THEN NULL; END \$\$"
docker exec "$dev" psql -U "$user" -d gigachad -tAc "select 'dev gigachad: ' || pg_size_pretty(pg_database_size('gigachad'))"
