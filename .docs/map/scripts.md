# `scripts`

?

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`check.sh`](scripts/check.sh.md)                               | Moved to factory/gates.sh. Kept for factory tasks started before the move: their `factory.yaml` still names this path. |
| [`dev-db-from-prod.sh`](scripts/dev-db-from-prod.sh.md)         | Replace the dev database with a copy of production's, so the dev stack can try anything on real data. Reads production… |
| [`import_all_sessions.py`](scripts/import_all_sessions.py.md)   | One-time move of every old Pi and OMP session into a t3 engine thread, with the session's own timestamps. |
| [`migrate_memory.py`](scripts/migrate_memory.py.md)             | One-time move of every login's old memories (the Postgres `memory/*` documents) into its memory-store root. |
| [`setup-postgres.sh`](scripts/setup-postgres.sh.md)             | Bootstrap only the development database, never the application servers. |
| [`sync-factory-answers.sh`](scripts/sync-factory-answers.sh.md) | Copies the installed factory release's answer types into src/frontend/lib/factory-answers/, which the frontend imports… |
