# `db/schema/0002_change_notify.sql`

Announces every new change-log row over PostgreSQL notifications, so devices sync without polling.

Consumes:
- Inserts into the change log

Provides:
- A JSON message on the channel `gigachad_changes` for each committed change

Invariants:
- The message carries metadata only: PostgreSQL limits it to 8 kB, so subscribers fetch the resource by its key

Facts:
- Later steps replace the function to add fields; the message in force is the one of 0015_change_operation.sql

## Directory

- [`db/schema/`](../schema.md)
