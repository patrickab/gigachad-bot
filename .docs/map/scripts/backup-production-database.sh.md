# `scripts/backup-production-database.sh`

Backs up the production database to the user's home folder and keeps the newest three backups.
Entry: Weekly production database backup, also run by hand

`deploy/gigachad-bot-backup.timer` runs it weekly; it can also be run by hand.

Consumes:
- The Docker container `gigachad-prod-postgres-1` and its `pg_dump` and `pg_restore`, on database `gigachad` with the current user's name

Provides:
- Custom-format dumps `~/backups/gigachad/prod-gigachad-<time>.dump`, readable by their owner only
- An older backup is deleted only after the new dump was read back whole, so a failed run deletes none

Invariants:
- File names carry the time in a sortable form: deleting the oldest relies on name order

Facts:
- The check reads the dump through `pg_restore` into `/dev/null`; it restores into no database
- A dump keeps the suffix `.partial` until verified and is removed on failure

## Directory

- [`scripts/`](../scripts.md)
