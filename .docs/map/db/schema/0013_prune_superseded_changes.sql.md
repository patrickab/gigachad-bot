# `db/schema/0013_prune_superseded_changes.sql`

Trims the change log to the latest entry per resource and adds the index that keeps it trimmed.

A device that catches up needs only the last change of each resource. This step clears the backlog once; from then on the app removes older entries with each write.

Consumes:
- The change log

Provides:
- The index the app's pruning on write uses

Invariants:
- The latest row of each resource always stays, deletes included, so catching up from any point gives the same result

Facts:
- The change log is therefore no history: it cannot answer what changed before the last write

## Directory

- [`db/schema/`](../schema.md)
