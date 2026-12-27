# `scripts/dev-db-from-prod.sh`

Replaces the development database with a copy of production's, to try things on real data.
Entry: Command `scripts/dev-db-from-prod.sh`

Consumes:
- The Docker containers `gigachad-prod-postgres-1` and `gigachad-dev-postgres-1`
- The user service `gigachad-bot-dev`, stopped during the restore and started again on exit

Provides:
- A development database with production's data, without the pending work that would act on real threads

Invariants:
- Production is only read, through `pg_dump`
- After a successful restore the copy loses its pending workspace follow-ups and worktree requests, its spare threads and thread start places, and its scheduled tasks are paused, else the dev backend would repeat production's work
- A table or column that production's schema still lacks is skipped; each pending column is cleared by a statement of its own

Facts:
- A new table or column that makes the backend act on its own on copied rows must be added to the cleanup
- The development database is dropped without asking or backup, before the dump starts: a failed copy leaves an empty or partial database, nothing is cleared and the service is started all the same

## Directory

- [`scripts/`](../scripts.md)
