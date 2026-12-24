# `scripts/dev-db-from-prod.sh`

Replaces the development database with a copy of production's, to try things on real data.
Entry: Command `scripts/dev-db-from-prod.sh`

Consumes:
- The Docker containers `gigachad-prod-postgres-1` and `gigachad-dev-postgres-1`
- The user service `gigachad-bot-dev`, stopped during the restore and started again on exit

Provides:
- A development database with production's data

Invariants:
- Production is only read, through `pg_dump`
- Pending workspace follow-ups are cleared in the copy once the restore succeeded, else the dev backend would message and review the real threads; after a failed restore they are not cleared, and the service is started all the same

Facts:
- The development database is dropped without asking or backup
- The database is dropped before the dump starts, so a failed copy leaves an empty or partial dev database

## Directory

- [`scripts/`](../scripts.md)
