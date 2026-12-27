#!/usr/bin/env bash
# Replaces the development database with a copy of production's, which is only read. The dev stack is stopped meanwhile.
# Usage: scripts/dev-db-from-prod.sh
set -euo pipefail

prod=gigachad-prod-postgres-1
dev=gigachad-dev-postgres-1
user="$(whoami)"

systemctl --user stop gigachad-bot-dev
trap 'systemctl --user start gigachad-bot-dev' EXIT
# Stopped with the dev stack, which starts it
docker start "$dev" >/dev/null

docker exec "$dev" psql -U "$user" -d postgres -qc "DROP DATABASE IF EXISTS gigachad WITH (FORCE)" -c "CREATE DATABASE gigachad"
docker exec "$prod" pg_dump -U "$user" -d gigachad -Fc | docker exec -i "$dev" pg_restore -U "$user" -d gigachad --no-owner --exit-on-error
# Pending work of production's workspaces would message and review the real threads.
# Production may still lack a column, so each is cleared on its own.
for pending in follow_up worktree_request; do
  docker exec "$dev" psql -U "$user" -d gigachad -v ON_ERROR_STOP=1 -qc \
    "DO \$\$ BEGIN UPDATE thread_workspaces SET $pending = NULL; EXCEPTION WHEN undefined_column THEN NULL; END \$\$"
done
# Spare threads are production's to use, and none is prepared for its users' start places
docker exec "$dev" psql -U "$user" -d gigachad -v ON_ERROR_STOP=1 -qc \
  "DO \$\$ BEGIN DELETE FROM agent_threads USING thread_spares spare WHERE spare.thread_id = agent_threads.thread_id; DELETE FROM thread_start_places; EXCEPTION WHEN undefined_table THEN NULL; END \$\$"
# Paused, or every scheduled prompt would go out twice
docker exec "$dev" psql -U "$user" -d gigachad -v ON_ERROR_STOP=1 -qc \
  "DO \$\$ BEGIN UPDATE scheduled_tasks SET enabled = false, next_run_at = NULL; EXCEPTION WHEN undefined_table THEN NULL; END \$\$"
docker exec "$dev" psql -U "$user" -d gigachad -tAc "select 'dev gigachad: ' || pg_size_pretty(pg_database_size('gigachad'))"
