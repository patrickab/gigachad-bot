# `db/schema/0002_change_notify.sql`

Announces every new change-log row over PostgreSQL notifications, so devices sync without polling.

Consumes:
- Inserts into the change log

Provides:
- The channel `gigachad_changes`, on which each committed change is announced as JSON

Invariants:
- The message carries metadata only: PostgreSQL limits it to 8 kB, so subscribers fetch the resource by its key

Facts:
- Its function and trigger are replaced by 0039_change_commit_order.sql, which holds the message in force

## Directory

- [`db/schema/`](../schema.md)
